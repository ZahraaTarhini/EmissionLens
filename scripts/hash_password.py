"""python scripts/hash_password.py <password>  ->  bcrypt hash for AUTH_USERS"""
import sys

from app.auth import hash_password

if __name__ == "__main__":
    print(hash_password(sys.argv[1]))
