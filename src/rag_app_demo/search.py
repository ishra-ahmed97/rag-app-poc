import lancedb

db = lancedb.connect("data/lancedb")

table_name = "BN-81_Operations_2"

# Open the table created by LanceDB.from_documents()
table = db.open_table(f"{table_name}.pdf")

# Convert to DataFrame
df = table.to_pandas()

# Remove vector column
df = df.drop(columns=["vector"], errors="ignore")

# Export to Excel
df.to_excel(f"{table_name}.xlsx", index=False, engine="openpyxl")

print(df.to_string(index=False))
print("Exported successfully to documents.xlsx")
