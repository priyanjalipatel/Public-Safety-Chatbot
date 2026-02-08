import pandas as pd
import bcrypt
import os
from typing import Dict

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(CURRENT_DIR, "login_credentials_encrypted.csv")


class AuthError(Exception):
    pass


def authenticate_user(
    username: str,
    password: str,
    role: str,
) -> Dict[str, str]:

    if not username or not password or not role:
        raise AuthError("Missing credentials")

    if not os.path.exists(CSV_PATH):
        raise AuthError("Credential store not found")

    df = pd.read_csv(CSV_PATH)

    for _, row in df.iterrows():
        if (
            row["username"].strip() == username
            and row["role"].strip().lower() == role.lower()
        ):
            stored_hash = row["password"].encode("utf-8")

            if bcrypt.checkpw(password.encode("utf-8"), stored_hash):
                return {
                    "user_id": str(row["user_id"]),
                    "role": row["role"].lower(),
                    "account": str(row["account"]),
                }

            raise AuthError("Invalid password")

    raise AuthError("Invalid username or role")
