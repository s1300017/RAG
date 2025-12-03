import click
from src.pipeline import index_documents, answer_query
import asyncio
import os

@click.group()
def cli():
    """CLI for the local RAG pipeline"""
    pass

@cli.command()
@click.argument('paths', nargs=-1, type=click.Path(exists=True))
def index(paths):
    """Index documents located at the given PATHS"""
    if not paths:
        click.echo('No paths provided.')
        return
    async def _run():
        await index_documents(list(paths))
    asyncio.run(_run())
    click.echo(f'Indexed {len(paths)} document(s).')

@cli.command()
@click.argument('query')
@click.option('--top-k', default=5, help='Number of top documents to use')
def query(query, top_k):
    """Answer a QUERY using the RAG pipeline"""
    async def _run():
        result = await answer_query(query, top_k=top_k)
        click.echo('\nAnswer:\n' + result['answer'])
    try:
        asyncio.run(_run())
    except RuntimeError as e:
        click.echo(f'Error: {e}')

if __name__ == '__main__':
    cli()
