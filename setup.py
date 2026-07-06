# ** GENERATED FILE: DO NOT EDIT! **
import itertools
import re
import setuptools
with open('dzai/__version__.py', 'r', encoding='utf-8') as fp:
    text = fp.read()
    VERSION, = re.findall(r"__version__\s*=\s*'(.*)'", text)
with open('README.md', 'r', encoding='utf-8') as fp:
    README = fp.read()
setuptools.setup(
    name='dzai',
    version=VERSION,
    description='Datazoom AI',
    long_description=README,
    long_description_content_type='text/markdown',
    author='PUC-Behring Institute for AI',
    author_email='glima@puc-rio.br',
    url='https://github.com/PUC-Behring-Institute-for-AI/datazoom-ai',
    license='Apache-2.0',
    classifiers=[ 'License :: OSI Approved :: Apache Software License', 'Programming Language :: Python', 'Programming Language :: Python :: 3', 'Programming Language :: Python :: 3.9', 'Programming Language :: Python :: 3.10', 'Programming Language :: Python :: 3.11', 'Programming Language :: Python :: 3.12', 'Programming Language :: Python :: 3.13', 'Programming Language :: Python :: 3.14', ],
    python_requires='>=3.9',
    packages=setuptools.find_packages(exclude=['tests', 'tests.*']),
    package_data={ 'dzai': ['py.typed'], 'dzai.census_br.data': ['**/*.csv'], 'dzai.census_br.data': ['**/*.md'], 'dzai.task.prompts': ['**/*.mustache'], },
    include_package_data=True,
    package_dir={'dzai': 'dzai'},
    install_requires=[ 'click', 'langchain', 'mistune', 'pandas', 'pandas-stubs', 'scikit-learn', 'tabulate', 'types-click', 'types-tabulate', 'typing-extensions', ],
    extras_require={'all': [*['flake8', 'isort', 'mypy', 'pylint', 'pyright', 'pytest', 'pytest-asyncio', 'pytest-cov', 'pytest-mypy', 'pyupgrade', 'setuptools', 'tox'], *itertools.chain(*{ 'docs': [ 'mkdocs', 'mkdocs-material', 'mkdocstrings-python', 'pymdown-extensions', ], 'extra': [ 'flask', 'langchain-deepseek', 'langchain-google-genai', 'langchain-ollama', 'langchain-openai', 'matplotlib', 'tqdm', 'types-tqdm', ], }.values())], 'dev': ['build', 'twine', *[*['flake8', 'isort', 'mypy', 'pylint', 'pyright', 'pytest', 'pytest-asyncio', 'pytest-cov', 'pytest-mypy', 'pyupgrade', 'setuptools', 'tox'], *itertools.chain(*{ 'docs': [ 'mkdocs', 'mkdocs-material', 'mkdocstrings-python', 'pymdown-extensions', ], 'extra': [ 'flask', 'langchain-deepseek', 'langchain-google-genai', 'langchain-ollama', 'langchain-openai', 'matplotlib', 'tqdm', 'types-tqdm', ], }.values())]], 'tests': ['flake8', 'isort', 'mypy', 'pylint', 'pyright', 'pytest', 'pytest-asyncio', 'pytest-cov', 'pytest-mypy', 'pyupgrade', 'setuptools', 'tox'], **{ 'docs': [ 'mkdocs', 'mkdocs-material', 'mkdocstrings-python', 'pymdown-extensions', ], 'extra': [ 'flask', 'langchain-deepseek', 'langchain-google-genai', 'langchain-ollama', 'langchain-openai', 'matplotlib', 'tqdm', 'types-tqdm', ], }},
    entry_points={ 'console_scripts': ['dzai = dzai.cli:cli'], },
    zip_safe=False,
)
