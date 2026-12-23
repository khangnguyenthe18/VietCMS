from alembic import command
from sqlalchemy import inspect

from app.database import Base, engine


def test_migrations_create_every_model_table_and_column():
    inspector = inspect(engine)
    for table in Base.metadata.sorted_tables:
        columns = {column["name"] for column in inspector.get_columns(table.name)}
        assert columns >= set(table.columns.keys()), table.name


def test_outbox_migration_can_be_rolled_back(alembic_config):
    command.downgrade(alembic_config, "003")
    assert not inspect(engine).has_table("outbox_events")
    command.upgrade(alembic_config, "head")
    assert inspect(engine).has_table("outbox_events")
