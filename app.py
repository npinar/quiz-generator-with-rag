# PDF RAG Quiz Generator with OpenAI and Gradio

import gradio as gr
import openai
import PyPDF2
import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import tempfile
import logging
from dotenv import load_dotenv
import re

# Load environment variables
load_dotenv(override=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFQuizRAG:
    def __init__(self):
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize variables
        self.pdf_chunks = []
        self.embeddings = None
        self.index = None
        self.current_quiz = []
        self.user_answers = []
        
    def extract_text_from_pdf(self, pdf_file) -> str:
        """Extract text from uploaded PDF file."""
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(pdf_file)
                tmp_file_path = tmp_file.name
            
            # Extract text
            text = ""
            with open(tmp_file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            
            # Clean up
            os.unlink(tmp_file_path)
            
            # Filter out non-core content
            filtered_text = self.filter_core_content(text.strip())
            
            return filtered_text
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            return ""
    
    def filter_core_content(self, text: str) -> str:
        """Filter out table of contents, appendices, and other non-core content."""
        lines = text.split('\n')
        filtered_lines = []
        skip_section = False
        
        # Patterns to identify sections to skip
        toc_patterns = [
            r'^(table of contents|contents|index)$',
            r'^(table of contents|contents|index)\s*\.{2,}',
            r'^\s*contents\s*$',
            r'^\s*table\s+of\s+contents\s*$'
        ]
        
        appendix_patterns = [
            r'^appendix\s*[a-z]?\.?\s*',
            r'^references?\s*$',
            r'^bibliography\s*$',
            r'^glossary\s*$',
            r'^index\s*$',
            r'^acknowledgments?\s*$',
            r'^about\s+the\s+author',
            r'^further\s+reading\s*$',
            r'^additional\s+resources\s*$'
        ]
        
        # Skip patterns - content that's typically not useful for quizzes
        skip_patterns = [
            r'^\s*page\s+\d+\s*$',  # Page numbers
            r'^\s*\d+\s*$',         # Standalone numbers
            r'^chapter\s+\d+\s*$',  # Standalone chapter headers
            r'^\s*\.\.\.\s*$',      # Dots/ellipsis
            r'^\s*[-_=]{3,}\s*$',   # Separator lines
        ]
        
        for line in lines:
            line_lower = line.lower().strip()
            line_stripped = line.strip()
            
            # Skip empty lines
            if not line_stripped:
                continue
            
            # Check if we're entering a section to skip
            skip_this_section = False
            
            # Check for table of contents
            for pattern in toc_patterns:
                if re.match(pattern, line_lower):
                    skip_section = True
                    skip_this_section = True
                    break
            
            # Check for appendix and references
            for pattern in appendix_patterns:
                if re.match(pattern, line_lower):
                    skip_section = True
                    skip_this_section = True
                    break
            
            # Check if we're starting main content (reset skip flag)
            main_content_indicators = [
                r'^(introduction|chapter\s+1|1\.\s*introduction)',
                r'^abstract\s*$',
                r'^summary\s*$',
                r'^overview\s*$',
                r'^1\.\s*',  # Chapter 1
                r'^chapter\s+one'
            ]
            
            for pattern in main_content_indicators:
                if re.match(pattern, line_lower) and not skip_this_section:
                    skip_section = False
                    break
            
            # Skip current section
            if skip_section:
                continue
            
            # Skip lines that match skip patterns
            skip_line = False
            for pattern in skip_patterns:
                if re.match(pattern, line_lower):
                    skip_line = True
                    break
            
            if skip_line:
                continue
            
            # Skip lines that are mostly dots or numbers (TOC entries)
            if re.match(r'^[.\s\d]*$', line_stripped) and len(line_stripped) > 10:
                continue
            
            # Skip very short lines that are likely headers/footers
            if len(line_stripped) < 3:
                continue
            
            # Add line to filtered content
            filtered_lines.append(line)
        
        filtered_text = '\n'.join(filtered_lines)
        
        # Additional cleaning - remove excessive whitespace
        filtered_text = re.sub(r'\n\s*\n\s*\n+', '\n\n', filtered_text)
        filtered_text = re.sub(r'[ \t]+', ' ', filtered_text)
        
        return filtered_text.strip()
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
                
        return chunks
    
    def create_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Create embeddings for text chunks."""
        return self.embedding_model.encode(chunks)
    
    def build_vector_index(self, embeddings: np.ndarray):
        """Build FAISS vector index."""
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings.astype('float32'))
        return index
    
    def retrieve_relevant_chunks(self, query: str, k: int = 3) -> List[str]:
        """Retrieve most relevant chunks for a query."""
        if self.index is None or not self.pdf_chunks:
            return []
        
        query_embedding = self.embedding_model.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        
        relevant_chunks = []
        for idx in indices[0]:
            if idx < len(self.pdf_chunks):
                relevant_chunks.append(self.pdf_chunks[idx])
                
        return relevant_chunks
    
    def generate_quiz_questions(self, num_questions: int = 5, difficulty: str = "Medium") -> List[Dict]:
        """Generate quiz questions using OpenAI based on PDF content."""
        if not self.pdf_chunks:
            return []
        
        # Sample content from different parts of the document for better coverage
        sample_chunks = []
        if len(self.pdf_chunks) >= 5:
            # Take chunks from beginning, middle, and end
            chunk_indices = [0, len(self.pdf_chunks)//4, len(self.pdf_chunks)//2, 
                           3*len(self.pdf_chunks)//4, len(self.pdf_chunks)-1]
            sample_chunks = [self.pdf_chunks[i] for i in chunk_indices]
        else:
            sample_chunks = self.pdf_chunks
        
        context = "\n\n".join(sample_chunks)
        
        prompt = f"""Based on the following CORE CONTENT from a document, create {num_questions} multiple-choice quiz questions at {difficulty} difficulty level.

IMPORTANT INSTRUCTIONS:
- Focus ONLY on the main concepts, theories, and key information
- DO NOT create questions about:
  * Page numbers, chapter numbers, or document structure
  * Table of contents entries
  * References, citations, or bibliography items  
  * Appendix materials or supplementary content
  * Author names or publication details
- CREATE questions about:
  * Core concepts and main ideas
  * Key facts and important information
  * Processes, procedures, or methodologies described
  * Definitions of important terms
  * Cause and effect relationships
  * Problem-solving approaches

CORE CONTENT:
{context[:3000]}  

Requirements:
1. Generate exactly {num_questions} questions about the MAIN CONTENT only
2. Each question should have 4 multiple choice options (A, B, C, D)
3. Include the correct answer
4. Questions should test understanding of core concepts, not memorization of trivial details
5. Difficulty level: {difficulty}
6. Cover different key topics from the content
7. Avoid questions about document structure or formatting

Return the response as a JSON array with this exact format:
[
  {{
    "question": "Question text here?",
    "options": [
      "A) Option A text",
      "B) Option B text", 
      "C) Option C text",
      "D) Option D text"
    ],
    "correct_answer": "A",
    "explanation": "Brief explanation focusing on the core concept"
  }}
]

Make sure the JSON is valid and properly formatted."""

        try:
            response = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful quiz generator that creates educational multiple-choice questions about core content and main concepts. You avoid questions about document structure, page numbers, references, or trivial details. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2000
            )
            
            content = response.choices[0].message.content.strip()
            
            # Clean the response to extract JSON
            if content.startswith('```json'):
                content = content[7:-3]
            elif content.startswith('```'):
                content = content[3:-3]
            
            questions = json.loads(content)
            return questions
            
        except Exception as e:
            logger.error(f"Error generating quiz questions: {e}")
            return []
    
    def get_ai_feedback(self, question: str, user_answer: str, correct_answer: str) -> str:
        """Get AI feedback on user's answer."""
        if not self.pdf_chunks:
            return "No content available for feedback."
        
        # Get relevant context
        relevant_chunks = self.retrieve_relevant_chunks(question, k=2)
        context = "\n".join(relevant_chunks)
        
        prompt = f"""Based on the following context, provide feedback on the user's answer:

Context: {context[:1000]}

Question: {question}
User's Answer: {user_answer}
Correct Answer: {correct_answer}

Provide constructive feedback that:
1. Explains why the correct answer is right
2. If the user was wrong, gently explains the mistake
3. References the source material
4. Keeps it concise and educational

Feedback:"""

        try:
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful tutor providing constructive feedback on quiz answers."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=200
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error getting AI feedback: {e}")
            return "Unable to generate feedback at this time."

# Initialize the RAG system
rag_system = PDFQuizRAG()

def process_pdf(pdf_file, num_questions, difficulty):
    """Process uploaded PDF and generate quiz."""
    if pdf_file is None:
        return "Please upload a PDF file.", "", gr.update(visible=False), gr.update(visible=False)
    
    try:
        # Extract text from PDF
        text = rag_system.extract_text_from_pdf(pdf_file)
        if not text:
            return "Could not extract text from PDF. Please try a different file.", "", gr.update(visible=False), gr.update(visible=False)
        
        # Chunk the text
        rag_system.pdf_chunks = rag_system.chunk_text(text)
        
        # Create embeddings and vector index
        rag_system.embeddings = rag_system.create_embeddings(rag_system.pdf_chunks)
        rag_system.index = rag_system.build_vector_index(rag_system.embeddings)
        
        # Generate quiz questions
        rag_system.current_quiz = rag_system.generate_quiz_questions(num_questions, difficulty)
        rag_system.user_answers = []
        
        if not rag_system.current_quiz:
            return "Failed to generate quiz questions. Please try again.", "", gr.update(visible=False), gr.update(visible=False)
        
        # Format first question
        first_question = rag_system.current_quiz[0]
        question_text = f"Question 1 of {len(rag_system.current_quiz)}\n\n{first_question['question']}\n\n"
        question_text += "\n".join(first_question['options'])
        
        return (
            f"✅ Successfully processed PDF! Generated {len(rag_system.current_quiz)} questions.",
            question_text,
            gr.update(visible=True),
            gr.update(visible=True)
        )
        
    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        return f"Error processing PDF: {str(e)}", "", gr.update(visible=False), gr.update(visible=False)

def submit_answer(answer):
    """Submit answer and move to next question."""
    if not rag_system.current_quiz or not answer:
        return "Please select an answer.", "", gr.update(visible=True), gr.update(visible=True)
    
    current_q_idx = len(rag_system.user_answers)
    if current_q_idx >= len(rag_system.current_quiz):
        return "Quiz completed!", "", gr.update(visible=False), gr.update(visible=False)
    
    current_question = rag_system.current_quiz[current_q_idx]
    
    # Store user answer
    is_correct = answer == current_question['correct_answer']
    rag_system.user_answers.append({
        'question': current_question['question'],
        'user_answer': answer,
        'correct_answer': current_question['correct_answer'],
        'is_correct': is_correct,
        'explanation': current_question.get('explanation', '')
    })
    
    # Check if quiz is complete
    if current_q_idx + 1 >= len(rag_system.current_quiz):
        # Quiz complete - show results
        score = sum(1 for ans in rag_system.user_answers if ans['is_correct'])
        total = len(rag_system.user_answers)
        percentage = (score / total) * 100
        
        results = f"🎉 Quiz Complete!\n\nScore: {score}/{total} ({percentage:.1f}%)\n\n"
        
        for i, ans in enumerate(rag_system.user_answers, 1):
            status = "✅" if ans['is_correct'] else "❌"
            results += f"{status} Question {i}: {ans['question'][:50]}...\n"
            results += f"   Your answer: {ans['user_answer']} | Correct: {ans['correct_answer']}\n"
            if ans['explanation']:
                results += f"   💡 {ans['explanation']}\n"
            results += "\n"
        
        return results, "", gr.update(visible=False, value=None), gr.update(visible=False)
    
    # Show next question
    next_q_idx = current_q_idx + 1
    next_question = rag_system.current_quiz[next_q_idx]
    
    # Get AI feedback for current answer
    feedback = ""
    if is_correct:
        feedback = f"✅ Correct! {current_question.get('explanation', '')}\n\n"
    else:
        ai_feedback = rag_system.get_ai_feedback(
            current_question['question'], 
            answer, 
            current_question['correct_answer']
        )
        feedback = f"❌ Incorrect. {ai_feedback}\n\n"
    
    question_text = f"{feedback}Question {next_q_idx + 1} of {len(rag_system.current_quiz)}\n\n"
    question_text += f"{next_question['question']}\n\n"
    question_text += "\n".join(next_question['options'])
    
    return "", question_text, gr.update(visible=True, value=None), gr.update(visible=True)

def reset_quiz():
    """Reset the quiz to start over."""
    rag_system.current_quiz = []
    rag_system.user_answers = []
    return "", "", gr.update(visible=False, value=None), gr.update(visible=False)

# Create Gradio interface
def create_interface():
    with gr.Blocks(title="PDF Quiz Generator", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
        # 📚 AI-Powered PDF Quiz Generator
        
        Upload a PDF document and generate an interactive quiz based on its content using RAG (Retrieval-Augmented Generation).
        
        **Features:**
        - 📄 Extract content from any PDF
        - 🤖 AI-generated questions using OpenAI
        - 🧠 Smart retrieval using vector embeddings
        - 💬 Intelligent feedback and explanations
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📁 Upload & Settings")
                
                pdf_file = gr.File(
                    label="Upload PDF Document",
                    file_types=[".pdf"],
                    type="binary"
                )
                
                num_questions = gr.Slider(
                    minimum=3,
                    maximum=15,
                    value=5,
                    step=1,
                    label="Number of Questions"
                )
                
                difficulty = gr.Dropdown(
                    choices=["Easy", "Medium", "Hard"],
                    value="Medium",
                    label="Difficulty Level"
                )
                
                generate_btn = gr.Button("🚀 Generate Quiz", variant="primary")
                
                status = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=3
                )
            
            with gr.Column(scale=2):
                gr.Markdown("### ❓ Quiz Questions")
                
                question_display = gr.Textbox(
                    label="Question",
                    interactive=False,
                    lines=8,
                    placeholder="Upload a PDF and click 'Generate Quiz' to start!"
                )
                
                with gr.Row():
                    answer_choice = gr.Radio(
                        choices=["A", "B", "C", "D"],
                        label="Select your answer:",
                        visible=False
                    )
                
                with gr.Row():
                    submit_btn = gr.Button("Submit Answer", visible=False, variant="primary")
                    reset_btn = gr.Button("🔄 Reset Quiz", variant="secondary")
        
        # Event handlers
        generate_btn.click(
            fn=process_pdf,
            inputs=[pdf_file, num_questions, difficulty],
            outputs=[status, question_display, answer_choice, submit_btn]
        )
        
        submit_btn.click(
            fn=submit_answer,
            inputs=[answer_choice],
            outputs=[status, question_display, answer_choice, submit_btn]
        )
        
        reset_btn.click(
            fn=reset_quiz,
            outputs=[status, question_display, answer_choice, submit_btn]
        )
        
    return app

if __name__ == "__main__":    
    app = create_interface()
    app.launch( )