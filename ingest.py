from langchain_community.document_loaders import PyPDFLoader

print("Step 1")

loader = PyPDFLoader("data/attention.pdf")

print("Step 2")

documents = loader.load()

print("Step 3")

print(len(documents))