import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

load_dotenv()


def _build_url(username, password=None, host=None, port=None, database="postgres"):
    """Construye la URL usando TCP si hay contraseña, o socket local si no la hay."""
    if password:
        return URL.create(
            drivername="postgresql+psycopg2",
            username=username,
            password=password,
            host=host or "localhost",
            port=int(port) if port else 5432,
            database=database,
        )
    # Sin contraseña: usa Unix socket local (autenticación peer en Linux)
    return URL.create(
        drivername="postgresql+psycopg2",
        username=username,
        database=database,
    )


def init_database():
    """Crea el usuario y la base de datos si no existen."""
    admin_user = (
        os.getenv("POSTGRES_ADMIN_USER")
        or os.getenv("USER")
        or "postgres"
    )
    admin_password = os.getenv("POSTGRES_ADMIN_PASSWORD") or None

    target_user = os.getenv("POSTGRES_USER")
    target_password = os.getenv("POSTGRES_PASSWORD") or None
    target_db = os.getenv("POSTGRES_DB")

    if not target_user or not target_db:
        raise ValueError(
            "POSTGRES_USER y POSTGRES_DB deben estar definidos en el archivo .env"
        )

    admin_url = _build_url(
        username=admin_user,
        password=admin_password,
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        database="postgres",
    )

    # AUTOCOMMIT es obligatorio para CREATE DATABASE en PostgreSQL
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")

    try:
        with admin_engine.connect() as conn:
            # 1. Verificar y crear el usuario si no existe
            user_exists = conn.execute(
                text("SELECT 1 FROM pg_roles WHERE rolname = :user"),
                {"user": target_user},
            ).scalar()

            if not user_exists:
                if target_password:
                    conn.execute(
                        text(f'CREATE USER "{target_user}" WITH PASSWORD :pwd'),
                        {"pwd": target_password},
                    )
                else:
                    conn.execute(text(f'CREATE USER "{target_user}"'))
                print(f"Usuario creado: {target_user}")

            # 2. Verificar y crear la base de datos si no existe
            db_exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db"),
                {"db": target_db},
            ).scalar()

            if not db_exists:
                conn.execute(
                    text(f'CREATE DATABASE "{target_db}" OWNER "{target_user}"')
                )
                print(f"Base de datos creada: {target_db}")

    finally:
        admin_engine.dispose()


def get_engine():
    connection_url = _build_url(
        username=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD") or None,
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        database=os.getenv("POSTGRES_DB"),
    )

    return create_engine(connection_url)
