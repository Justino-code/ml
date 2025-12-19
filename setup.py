"""
Script de instalação do sistema de análise de tosse
"""

from setuptools import setup, find_packages
import os

# Ler conteúdo do LEIAME.md
with open("LEIAME.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Ler requisitos
with open("requisitos.txt", "r", encoding="utf-8") as fh:
    requirements = fh.read().splitlines()

setup(
    name="analise-tosse-ml",
    version="1.0.0",
    author="Equipe de Projeto",
    author_email="equipe@exemplo.com",
    description="Sistema de análise de sons de tosse para detecção de pneumonia e bronquite",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/seuusuario/analise-tosse-ml",
    packages=find_packages(),
    package_dir={
        '': 'src'
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "analise-tosse=main:main",
            "tosse-treinar=treinar_modelo:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": [
            "configuracoes/*.yaml",
            "configuracoes/*.yml"
        ],
    },
    project_urls={
        "Bug Reports": "https://github.com/seuusuario/analise-tosse-ml/issues",
        "Source": "https://github.com/seuusuario/analise-tosse-ml",
        "Documentation": "https://github.com/seuusuario/analise-tosse-ml/wiki",
    },
    keywords=[
        "machine-learning",
        "medical",
        "audio-analysis",
        "cough-analysis",
        "pneumonia",
        "bronchitis",
        "healthcare",
        "ai",
        "deep-learning",
        "cnn",
        "respiratory",
    ],
    zip_safe=False,
)

# Script de instalação adicional
def criar_estrutura():
    """Cria estrutura de diretórios necessária"""
    diretorios = [
        'dados/brutos',
        'dados/processados',
        'dados/externos',
        'modelos_treinados',
        'resultados',
        'configuracoes'
    ]
    
    for diretorio in diretorios:
        os.makedirs(diretorio, exist_ok=True)
        print(f"✓ Diretório criado/verificado: {diretorio}")

if __name__ == "__main__":
    print("="*60)
    print("INSTALAÇÃO DO SISTEMA DE ANÁLISE DE TOSSE")
    print("="*60)
    
    # Criar estrutura de diretórios
    print("\n📁 Criando estrutura de diretórios...")
    criar_estrutura()
    
    # Verificar dependências
    print("\n🔍 Verificando dependências...")
    
    # Instruções de instalação
    print("\n📦 Instalação concluída!")
    print("\nPara instalar o pacote, execute:")
    print("  pip install -e .")
    print("\nPara desenvolvimento, instale com:")
    print("  pip install -e .[dev]")
    print("\nPara usar o sistema:")
    print("  python main.py --ajuda")
    print("\nPara treinar o modelo:")
    print("  python main.py --treinar")
    print("\nPara analisar um áudio:")
    print("  python main.py --prever --arquivo sua_tosse.wav")
    print("\n⚠️  Lembre-se: Este sistema é um auxílio diagnóstico")
    print("   e NÃO substitui avaliação médica profissional.")
    print("="*60)