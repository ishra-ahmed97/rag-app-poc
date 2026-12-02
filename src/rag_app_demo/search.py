import lancedb

db = lancedb.connect("data/lancedb")

# Open the table created by LanceDB.from_documents()
table = db.open_table("documents")

# Convert to DataFrame
df = table.to_pandas()

# Remove vector column
df = df.drop(columns=["vector"], errors="ignore")

# Export to Excel
df.to_excel("documents.xlsx", index=False, engine="openpyxl")

print(df.to_string(index=False))
print("Exported successfully to documents.xlsx")
