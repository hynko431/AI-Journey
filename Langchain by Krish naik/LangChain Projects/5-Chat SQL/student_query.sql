-- 1. Create database
CREATE DATABASE IF NOT EXISTS students;

-- 2. Select the database (THIS WAS MISSING)
USE students;

-- 3. Drop table if it exists
DROP TABLE IF EXISTS STUDENT;

-- 4. Create table
CREATE TABLE STUDENT (
    NAME VARCHAR(25),
    CLASS VARCHAR(25),
    SECTION VARCHAR(5),
    MARKS INT
);

-- 5. Insert records
INSERT INTO STUDENT VALUES ('Siva', 'Gen AI', 'A', 95);
INSERT INTO STUDENT VALUES ('Venkata', 'Power BI', 'B', 78);
INSERT INTO STUDENT VALUES ('Bhanu', 'Agentic AI', 'B', 85);
INSERT INTO STUDENT VALUES ('Prakash', 'LLM', 'C', 65);
INSERT INTO STUDENT VALUES ('Vasi', 'AI & ML', 'B', 84);

-- 6. Verify
SELECT * FROM STUDENT;