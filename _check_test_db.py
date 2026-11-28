import asyncio
import asyncpg


async def main():
    conn = await asyncpg.connect(
        'postgresql://postgres:45.86.86.86@localhost:5432/proposal_intelligence_test'
    )
    try:
        ver = await conn.fetchval("select version_num from alembic_version")
        print('alembic_version:', ver)
        cols = await conn.fetch(
            "select column_name from information_schema.columns where table_name='draft_generation_runs' order by ordinal_position"
        )
        print('columns:', [r[0] for r in cols])
        audit = await conn.fetchval("select to_regclass('public.review_audit_events')")
        print('review_audit_events:', audit)
    finally:
        await conn.close()


asyncio.run(main())
