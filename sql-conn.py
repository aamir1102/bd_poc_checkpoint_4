from sqlalchemy import create_engine, text

# Manually replaced '@' with '%40' in the password
db_uri = "mysql+pymysql://root:invoker%400786@localhost:3306/bd_poc"

print("Attempting to connect to MySQL...")

try:
    # 1. Create engine
    engine = create_engine(db_uri)

    # 2. Open connection and execute a test query
    with engine.connect() as connection:
        result = connection.execute(text("SELECT COUNT(*) FROM employee_sales;"))
        row_count = result.scalar()
        
        print("\n Successful Connection!")
        print(f"Total rows found in 'employee_sales' table: {row_count}")

except Exception as e:
    print("\n Connection Failed!")
    print(f"Error details: {e}")