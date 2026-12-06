from werkzeug.security import check_password_hash, generate_password_hash


class WerkzeugPasswordHasher:
    def hash(self, password: str) -> str:
        return generate_password_hash(password)

    def verify(self, hashed_password: str, password: str) -> bool:
        return check_password_hash(hashed_password, password)
