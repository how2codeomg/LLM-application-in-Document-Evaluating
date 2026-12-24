import os
from dotenv import load_dotenv
from google import genai 
import PyPDF2
import re
import unicodedata
import json

# upload pdf resume in the project folder
pdf_path = "Sample_Resume.pdf"

# API integrate
# env
load_dotenv()
key = os.getenv("Gemini_api_key") # the key is secured in .env
client = genai.Client(api_key=key) # use free tier of Gemini model

# FYI: for fast testing, please comment env section above and uncomment the code below
# client = genai.Client(api_key="your_actual_api_here") 

# extract text from pdf 
def extract_text_from_pdf(pdf_path):
    extracted_text = ""
    with open(pdf_path, "rb") as file:
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        #in case it is >1 page
        for page in pdf_reader.pages: 
            extracted_text += page.extract_text()
    if extracted_text.strip():
        return extracted_text
    else:
        print("Warning: No text could be extracted from this PDF.")
        return None

# few adjustment for the texts before feed them to LLM
def clean_resume_text(text):
    # Normalize unicode char
    text = unicodedata.normalize("NFKC", text)
    # Fix words split
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collaspe word spacing out
    text = re.sub(
        r"\b(?:[A-Za-z] ){2,}[A-Za-z]\b",
        lambda m: m.group(0).replace(" ", ""),
        text
    )
    # Fix spaces before punctuation and inside brackets/parentheses
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    return text

# FYI, declare the job description
job_description = {
    "position": "AI & Data Solution Intern",
    "responsibilities": [
        "Understand user requirements and system needs",
        "Design and optimize AI prompts",
        "Design AI application architecture and workflows",
        "Develop AI applications using LLMs",
        "Test and evaluate AI application performance",
        "Collaborate with software engineering teams"
    ],
    "required_qualifications": {
        "programming": [
            "Python"
        ],
        "ai_skills": [
            "Prompt Engineering",
            "Context Engineering",
            "Large Language Models",
            "AI Applications",
            "Automation"
        ],
        "technical_knowledge": [
            "Natural Language Processing",
            "Machine Learning",
            "Data-driven Solutions"
        ],
        "technical_experience": [
            "API Integration",
            "JSON",
            "Automation Pipelines"
        ],
        "soft_skills": [
            "Analytical Thinking",
            "Problem Solving",
            "Collaboration"
        ]
    },
    "preferred_qualifications": [
        "n8n",
        "SQL",
        "Docker",
        "Cloud Platforms"
    ]
}

# LLM integration 
def analyze_resume(refined_text): # a parameter that waited to be fed with return text from cleaning function
    # Convert the JD dictionary into JSON
    jd_json = json.dumps(
        job_description,
        ensure_ascii=False,
        indent=2
    )
    # System prompt to LLM
    prompt = f"""
    You are an AI and Data solutions recruitment team.

    Your task is to evaluate a candidate's resume
    against the given Job Description.

    Evaluate the candidate based on this job description: {jd_json}
    And this is their resume: {refined_text}

    For each category:
    - Give a score from 0 to 100.
    - Explain the reason for the score.
    - Provide evidence from the resume.
    - Identify missing qualifications.

    You can refer to the following criteria as an aid:
    Programming & Technical Skills (Python, API, JSON, Automation Pipelines) for 25%
    AI & LLM Knowledge (LLM, Prompt Engineering, Context Engineering, NLP, ML) for 25%
    AI Application Development (System Architecture, Workflow, AI Application Design) for 20%
    Testing & Problem Solving (Testing, Performance Evaluation, Analytical Thinking) for 15%
    Collaborations (Requirement Gathering, Teamwork, Communication) for 10%
    Preferred Tools for (n8n, SQL, Docker, Cloud Platforms) 5%

    Important rules:
    - Do not invent candidate qualifications.
    - Use only information found in the resume.
    - Distinguish between demonstrated skills
    and skills merely mentioned.
    - Return the result in the required JSON format.
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    return response.text

# Main program, calling the rest function step by step
def main():
    # Step 1: Extract text from resume
    resume_text = extract_text_from_pdf(pdf_path)
    cleaned_resume = clean_resume_text(resume_text)
    result = analyze_resume(cleaned_resume)
    print("Analysis Complete")
    print(result)

if __name__ == "__main__":
    main()