from openai import OpenAI
import os
from pinecone import Pinecone
PINECONE_API_KEY = "pcsk_3qpRam_4nELdFWpamqCjPt6xZafNtmo1XZ4yuk6EUYBw9uhGrpYSjhtccbYq3nhyhKGyY6" # store in .env
pc = Pinecone(api_key=PINECONE_API_KEY)
client = OpenAI(api_key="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")
index = pc.Index("chatbot-index")

# Create embedding
text = "Pinecone is a vector database for similarity search."
embedding = client.embeddings.create(
    model="text-embedding-3-small",
    input=text
).data[0].embedding

# Insert into Pinecone
index.upsert(vectors=[
    {"id": "1", "values": embedding, "metadata": {"source": "intro"}}
])
