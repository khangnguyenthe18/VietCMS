"""Password hashing for admin accounts."""
import hmac

from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def is_hashed(stored: str) -> bool:
    return pwd_context.identify(stored) is not None


def verify_password(password: str, stored: str) -> bool:
    """Check a password against a bcrypt hash or a plain-text value from before hashing."""
    if is_hashed(stored):
        return pwd_context.verify(password, stored)
    return hmac.compare_digest(password.encode("utf-8"), stored.encode("utf-8"))
