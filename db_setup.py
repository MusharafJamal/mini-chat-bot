import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import google.generativeai as genai
import time

# --- 1. SAFE LOADING OF API KEYS ---
load_dotenv() # Load variables from .env file
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")



if not GOOGLE_API_KEY or not PINECONE_API_KEY:
    raise ValueError("API keys not found. Please set them in your .env file.")

# --- 2. INITIALIZE CLIENTS ---
pc = Pinecone(api_key=PINECONE_API_KEY)
genai.configure(api_key=GOOGLE_API_KEY)
print("Clients initialized successfully.")

# --- 3. CREATE PINECODE INDEX (IF NEEDED) ---
index_name = "chatbot-index"
# The dimension MUST match the embedding model (Gemini is 768)
correct_dimension = 768

if index_name not in [i["name"] for i in pc.list_indexes()]:
    print(f"Index '{index_name}' not found. Creating a new one with {correct_dimension} dimensions...")
    pc.create_index(
        name=index_name,
        dimension=correct_dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print("Index created successfully.")
else:
    print(f"Index '{index_name}' already exists.")

# --- 4. CONNECT TO INDEX ---
index = pc.Index(index_name)
print("Connected to Pinecone index. Stats:", index.describe_index_stats())

# --- 5. PREPARE, EMBED, AND UPSERT DOCUMENTS ---
documents_to_process = [
    {"id": "doc-kerala-1", "text": "The Kerala backwaters are a network of brackish lagoons and lakes running parallel to the Arabian Sea coast."},
    {"id": "doc-kerala-2", "text": "Sadya is a traditional feast of Kerala, typically served on a banana leaf and featuring over 20 different vegetarian dishes."},
    {"id": "doc-kerala-3", "text": "Kathakali is a major form of classical Indian dance, known for its elaborate makeup, costumes, and detailed gestures."}
]

print(f"\nProcessing {len(documents_to_process)} documents...")
for doc in documents_to_process:
    try:
        print(f"Embedding document: {doc['id']}...")
        # Manually create the embedding with Gemini
        response = genai.embed_content(
            model="models/embedding-001",
            content=doc["text"],
            task_type="RETRIEVAL_DOCUMENT"
        )
        embedding_vector = response['embedding']

        # Upsert the vector into the standard Pinecone index
        index.upsert(vectors=[
            {"id": doc["id"], "values": embedding_vector, "metadata": {"text": doc["text"]}}
        ])
        print(f"Successfully upserted {doc['id']}.")

        # IMPORTANT: Add a delay to avoid hitting the Gemini free-tier rate limit
        time.sleep(1) # Sleep for 1 second between each API call

    except Exception as e:
        print(f"Failed to process document {doc['id']}. Error: {e}")


# --- 6. VERIFY THE RESULT ---
print("\nWaiting 10 seconds for the index to update...")
time.sleep(10)

final_stats = index.describe_index_stats()
print(f"Final index stats: {final_stats}")
print("\nDatabase setup script finished successfully!")


print("\n--- Starting Query Test ---")

# Define the user's question
query = "Tell me about traditional food in Kerala"
print(f"Test Query: '{query}'")

# Embed the query using the SAME Gemini model
print("Embedding the query...")
query_response = genai.embed_content(
    model="models/embedding-001",
    content=query,
    # Note: Use 'RETRIEVAL_QUERY' for the task_type when embedding a search query
    task_type="RETRIEVAL_QUERY"
)
query_embedding = query_response['embedding']

# Execute the search on Pinecone
print("Querying Pinecone to find the most relevant documents...")
results = index.query(
    vector=query_embedding,
    top_k=2, # Find the top 2 most similar documents
    include_metadata=True
)

# --- 8. PROCESS AND PRINT THE RESULTS ---
print("\n--- Query Results ---")
if results['matches']:
    for i, match in enumerate(results['matches']):
        score = match['score']
        metadata_text = match['metadata'].get('text', 'N/A')
        print(f"Result {i+1}:")
        print(f"  Score: {score:.4f} (How similar it is to the query)")
        print(f"  ID: {match['id']}")
        print(f"  Text: {metadata_text}")
        print("-" * 25)
else:
    print("No matches found for the query.")

print("\nScript finished successfully!")