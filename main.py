import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# שלב 1: קריאת קובצי ה-PDF
documents = []
for pdf_path in Path("data").glob("*.pdf"):
    loader = PyPDFLoader(str(pdf_path))
    for doc in loader.load():
        doc.metadata = {
            "source": pdf_path.name,
            "page": doc.metadata["page"] + 1,
        }
        documents.append(doc)
print("מספר עמודים:", len(documents))

# שלב 2: חלוקה למקטעים
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
)
chunks = splitter.split_documents(documents)
print("מספר מקטעים:", len(chunks))

# שלב 3: שמירה ב-ChromaDB
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
shutil.rmtree("chroma_db", ignore_errors=True)
db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db",
)
print("נשמרו במסד:", len(db.get()["ids"]))

# שלב 4: בדיקה
results = db.similarity_search("מי פיצח את האניגמה?", k=2)
for doc in results:
    print("-----")
    print(doc.metadata)
    print(doc.page_content)