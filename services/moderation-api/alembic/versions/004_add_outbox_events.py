"""Add outbox_events table

Revision ID: 004
Revises: 003
Create Date: 2026-12-23 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '004'
down_revision = '003'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'outbox_events',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('routing_key', sa.String(length=100), nullable=False),
        sa.Column('payload', sa.JSON(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('idx_outbox_events_created_at', 'outbox_events', ['created_at'])


def downgrade() -> None:
    op.drop_index('idx_outbox_events_created_at', table_name='outbox_events')
    op.drop_table('outbox_events')
