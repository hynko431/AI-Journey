import sqlite3

# Connect to sqlite3
connection = sqlite3.connect("student.db")
cursor = connection.cursor()

# First drop table if exists
cursor.execute("DROP TABLE IF EXISTS STUDENT")

# Now create the table with 4 columns
table_info = """
CREATE TABLE STUDENT(
    NAME VARCHAR(25),
    CLASS VARCHAR(25),
    SECTION VARCHAR(5),
    MARKS INT
)
"""
cursor.execute(table_info)

# Insert records
cursor.execute("INSERT INTO STUDENT VALUES('Siva', 'Gen AI', 'A', 95)")
cursor.execute("INSERT INTO STUDENT VALUES('Venkata', 'Power BI', 'B', 78)")
cursor.execute("INSERT INTO STUDENT VALUES('Bhanu', 'Agentic AI', 'B', 85)")
cursor.execute("INSERT INTO STUDENT VALUES('Prakash', 'LLM', 'C', 65)")
cursor.execute("INSERT INTO STUDENT VALUES('Vasi', 'AI & ML', 'B', 84)")

# Display all records
print("The inserted Records are:")
data = cursor.execute("SELECT * FROM STUDENT")
for row in data:
    print(row)
# connection.commit()
# cursor.execute("DROP TABLE IF EXISTS STUDENT")
# Commit changes and close
connection.commit()
connection.close()
