import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create data folder if it doesn't exist
os.makedirs('data', exist_ok=True)
logger.info("Data folder ready")

# Sample documents for RAG system
docs = [

    # ---------------------- GENERAL HR POLICIES ----------------------
    "Our company maintains a strict non-discrimination policy. All employees are treated equally irrespective of gender, age, ethnicity, or background. Any form of harassment or discrimination is not tolerated.",

    "Employees must maintain professional behavior at all times. Respectful communication, punctuality, and ethical conduct are essential expectations.",

    "Employees must wear their company ID card within the office premises at all times. Loss of ID should be immediately reported to HR.",

    "Working hours are 9:30 AM to 6:30 PM, Monday to Friday. Employees are expected to adhere to these timings unless prior approval is granted.",


    # ---------------------- LEAVE POLICY ----------------------
    "Employees are entitled to 20 days of paid leave per calendar year. This includes casual leave, sick leave, and earned leave combined.",

    "Employees are eligible for 12 days of casual leave per year. Casual leaves cannot be clubbed with earned leaves.",

    "Sick leave requires submission of a medical certificate if taken for more than two consecutive days.",

    "Earned leave must be applied at least 5 days in advance. Unused earned leave can be carried forward to the next year up to a maximum of 30 days.",

    "Maternity leave is provided for 26 weeks as per government regulations. Employees must inform HR at least 8 weeks prior.",

    "Paternity leave of 10 days is provided to male employees, valid within the first three months of childbirth.",

    "There are 10 paid public holidays as per the yearly holiday calendar circulated by HR.",


    # ---------------------- ATTENDANCE & WORK HOURS ----------------------
    "Employees must mark attendance using the biometric system or the official attendance portal.",

    "Late arrival beyond 10:00 AM for more than three days a month will be documented and may result in HR counseling.",

    "Work from home is allowed only with manager approval. Emergency WFH requests must be informed before 9:00 AM.",

    "Half-day is applicable if an employee works for less than 4.5 hours in a day.",


    # ---------------------- COMPANY ASSETS & SECURITY POLICY ----------------------
    "Company laptops and devices are to be used strictly for work-related purposes. Any misuse will be subject to disciplinary action.",

    "Employees must not share confidential documents, internal dashboards, or client data with unauthorized personnel.",

    "USB drives and external storage devices are restricted unless approved by the IT department.",

    "Before leaving the organization, employees must submit all company assets including laptops, chargers, ID cards, and project documents.",


    # ---------------------- INTERNET & EMAIL POLICY ----------------------
    "Official email must be used only for business communication. Sharing inappropriate or unauthorized content via email is prohibited.",

    "Employees should avoid accessing unverified websites or downloading unapproved third-party software on office devices.",


    # ---------------------- PERFORMANCE & PROBATION ----------------------
    "New employees undergo a probation period of 3 months. During this period, performance and behavior are closely monitored.",

    "Confirmation after probation depends on performance evaluation by the reporting manager and HR approval.",

    "Performance appraisal is conducted once a year, usually in April. Appraisal includes parameters like teamwork, delivery quality, and attendance.",


    # ---------------------- EXIT & NOTICE PERIOD ----------------------
    "Employees who resign must serve a notice period of 60 days unless exempted by management.",

    "During the notice period, employees are expected to complete pending tasks, hand over responsibilities, and support the transition process.",

    "Full and final settlement is processed within 45 days after the last working day.",

    "No employee is permitted to take long leaves during the notice period without exceptional approval.",


    # ---------------------- IT & PASSWORD POLICY ----------------------
    "Employees must update their system password every 60 days. Passwords should be at least 8 characters long and include letters, numbers, and a special symbol.",

    "Sharing login credentials with colleagues is strictly forbidden. Violations may lead to disciplinary actions.",


    # ---------------------- BENEFITS & ALLOWANCES ----------------------
    "The company provides health insurance coverage of ₹3,00,000 per employee, which includes hospitalization and emergency treatment.",

    "Employees are eligible for reimbursement of travel expenses incurred during client visits upon submission of valid bills.",

    "Annual team outing is organized once a year, funded by the company.",


    # ---------------------- CODE OF CONDUCT ----------------------
    "Smoking, alcohol consumption, or the use of recreational drugs inside office premises is strictly prohibited.",

    "Employees are expected to keep their workspace clean and maintain office hygiene.",

    "All employees must attend mandatory HR sessions, compliance meetings, and security awareness trainings."


]


logger.info(f"Loaded {len(docs)} sample documents")

# Load embedding model
try:
    logger.info("Loading Sentence Transformer model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    logger.info("✓ Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    raise

# Encode documents
try:
    logger.info("Encoding documents...")
    embeddings = model.encode(docs, convert_to_numpy=True)
    logger.info(f"✓ Encoded {embeddings.shape[0]} documents into {embeddings.shape[1]}-dimensional vectors")
except Exception as e:
    logger.error(f"Error encoding documents: {e}")
    raise

# Create FAISS index
try:
    logger.info("Creating FAISS index...")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    logger.info(f"✓ FAISS index created with {index.ntotal} vectors")
except Exception as e:
    logger.error(f"Error creating FAISS index: {e}")
    raise

# Save index and chunks
try:
    logger.info("Saving FAISS index...")
    faiss.write_index(index, 'data/faiss.index')
    logger.info("✓ FAISS index saved to data/faiss.index")
    
    logger.info("Saving document chunks...")
    np.save('data/chunks.npy', np.array(docs, dtype=object))
    logger.info("✓ Document chunks saved to data/chunks.npy")
    
    logger.info("\n" + "="*50)
    logger.info("✓ INDEXING COMPLETE!")
    logger.info("="*50)
    logger.info(f"Total documents indexed: {len(docs)}")
    logger.info(f"Vector dimension: {embeddings.shape[1]}")
    logger.info(f"Index file: data/faiss.index")
    logger.info(f"Chunks file: data/chunks.npy")
    logger.info("\nYou can now run: uvicorn app:app --reload")
    logger.info("="*50)
except Exception as e:
    logger.error(f"Error saving files: {e}")
    raise