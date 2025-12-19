"""
Script principal para treinar o modelo de classificação de tosse
"""

import os
import sys
import yaml
import torch
from torch.utils.data import DataLoader
import numpy as np

# Adicionar diretório src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Importar módulos do projeto
from modelos.modelo_cnn import CNNClassificadorTosse
from treinamento.treinador import TreinadorModeloTosse
from utilidades import carregar_configuracao, definir_semente
from dados.gerenciador_dados import GerenciadorDadosTosse


def preparar_dados_reais(config):
    """Prepara dados reais usando o gerenciador"""
    print("="*50)
    print("PREPARANDO DADOS REAIS")
    print("="*50)
    
    # Inicializar gerenciador
    gerenciador = GerenciadorDadosTosse()
    
    # 1. Escanear dados brutos
    print("\n1. Escaneando diretórios de dados...")
    df_rotulos = gerenciador.escanear_dados_brutos()
    
    if df_rotulos.empty:
        print("❌ Nenhum dado encontrado!")
        print("\nColoque seus arquivos de áudio em:")
        print("  dados/brutos/bronquite/   - Arquivos .wav de bronquite")
        print("  dados/brutos/pneumonia/   - Arquivos .wav de pneumonia")
        print("  dados/brutos/normal/      - Arquivos .wav de tosse normal")
        print("\nFormatos suportados: .wav, .mp3, .flac, .m4a, .ogg")
        return None, None, None
    
    print(f"✅ Encontrados {len(df_rotulos)} arquivos de áudio:")
    print(df_rotulos['classe'].value_counts().to_string())
    
    # 2. Carregar processador de áudio
    from preprocessamento.processador_audio import ProcessadorAudio
    processador = ProcessadorAudio(
        taxa_amostragem=config['preprocessamento']['taxa_amostragem']
    )
    
    # 3. Preparar dataset
    print("\n2. Processando arquivos de áudio...")
    datasets = gerenciador.preparar_dataset(processador)
    
    if not datasets:
        print("❌ Falha ao preparar datasets")
        return None, None, None
    
    # 4. Criar DataLoaders
    print("\n3. Criando DataLoaders...")
    dataloaders = gerenciador.criar_dataloaders(
        batch_size=config['treinamento']['tamanho_lote']
    )
    
    if not dataloaders:
        print("❌ Falha ao criar DataLoaders")
        return None, None, None
    
    print("\n✅ Dados preparados com sucesso!")
    print(f"   Treino: {len(datasets.get('treino', []))} amostras")
    print(f"   Validação: {len(datasets.get('validacao', []))} amostras")
    print(f"   Teste: {len(datasets.get('teste', []))} amostras")
    
    return (
        dataloaders.get('treino'),
        dataloaders.get('validacao'),
        dataloaders.get('teste')
    )


def preparar_dados_exemplo(config):
    """Prepara dados de exemplo (para testes)"""
    print("⚠️  USANDO DADOS DE EXEMPLO (para teste)")
    print("Adicione seus próprios dados em dados/brutos/")
    
    num_classes = len(config['modelo']['classes'])
    altura = config['modelo']['altura_espectrograma']
    largura = config['modelo']['largura_espectrograma']
    
    # Criar dados de exemplo
    num_treino = 100
    num_validacao = 20
    num_teste = 20
    
    # Dados de treino
    dados_treino = torch.randn(num_treino, 1, altura, largura)
    rotulos_treino = torch.randint(0, num_classes, (num_treino,))
    
    # Dados de validação
    dados_validacao = torch.randn(num_validacao, 1, altura, largura)
    rotulos_validacao = torch.randint(0, num_classes, (num_validacao,))
    
    # Dados de teste
    dados_teste = torch.randn(num_teste, 1, altura, largura)
    rotulos_teste = torch.randint(0, num_classes, (num_teste,))
    
    # Criar datasets simples
    from torch.utils.data import TensorDataset
    
    dataset_treino = TensorDataset(dados_treino, rotulos_treino)
    dataset_validacao = TensorDataset(dados_validacao, rotulos_validacao)
    dataset_teste = TensorDataset(dados_teste, rotulos_teste)
    
    # Criar dataloaders
    carregador_treino = DataLoader(
        dataset_treino,
        batch_size=config['treinamento']['tamanho_lote'],
        shuffle=True
    )
    
    carregador_validacao = DataLoader(
        dataset_validacao,
        batch_size=config['treinamento']['tamanho_lote'],
        shuffle=False
    )
    
    carregador_teste = DataLoader(
        dataset_teste,
        batch_size=config['treinamento']['tamanho_lote'],
        shuffle=False
    )
    
    return carregador_treino, carregador_validacao, carregador_teste


def verificar_dados_existem():
    """Verifica se existem dados reais"""
    import glob
    
    diretorios = ['dados/brutos/bronquite/', 'dados/brutos/pneumonia/', 'dados/brutos/normal/']
    formatos = ['*.wav', '*.mp3', '*.flac', '*.m4a', '*.ogg']
    
    total_arquivos = 0
    
    for diretorio in diretorios:
        for formato in formatos:
            arquivos = glob.glob(os.path.join(diretorio, formato))
            total_arquivos += len(arquivos)
    
    return total_arquivos > 0


def main():
    """Função principal"""
    print("="*60)
    print("SISTEMA DE CLASSIFICAÇÃO DE TOSSE - TREINAMENTO")
    print("="*60)
    
    # Carregar configuração
    config = carregar_configuracao()
    
    # Definir semente para reprodutibilidade
    definir_semente(config['treinamento']['sementes_aleatorias'])
    
    # Verificar se existem dados reais
    usar_dados_reais = verificar_dados_existem()
    
    # Preparar dados
    if usar_dados_reais:
        carregador_treino, carregador_validacao, carregador_teste = preparar_dados_reais(config)
    else:
        carregador_treino, carregador_validacao, carregador_teste = preparar_dados_exemplo(config)
    
    if not carregador_treino:
        print("❌ Falha ao preparar dados para treinamento")
        return
    
    # Criar modelo
    modelo = CNNClassificadorTosse(
        altura_entrada=config['modelo']['altura_espectrograma'],
        largura_entrada=config['modelo']['largura_espectrograma'],
        num_classes=len(config['modelo']['classes'])
    )
    
    print(f"\n🔧 MODELO CNN CRIADO")
    print("="*50)
    print(f"Nome: {modelo.__class__.__name__}")
    print(f"Parâmetros: {sum(p.numel() for p in modelo.parameters()):,}")
    print(f"Entrada: {config['modelo']['altura_espectrograma']}x{config['modelo']['largura_espectrograma']}")
    print(f"Classes: {config['modelo']['classes']}")
    
    # Criar treinador
    treinador = TreinadorModeloTosse(modelo)
    treinador.configurar_otimizador(
        taxa_aprendizagem=config['treinamento']['taxa_aprendizagem']
    )
    
    # Treinar modelo
    print(f"\n🚀 INICIANDO TREINAMENTO")
    print("="*50)
    print(f"Épocas: {config['treinamento']['epocas']}")
    print(f"Batch size: {config['treinamento']['tamanho_lote']}")
    print(f"Learning rate: {config['treinamento']['taxa_aprendizagem']}")
    
    historico = treinador.treinar(
        carregador_treino=carregador_treino,
        carregador_validacao=carregador_validacao,
        epocas=config['treinamento']['epocas']
    )
    
    # Avaliar modelo
    if carregador_teste:
        print(f"\n📊 AVALIANDO MODELO NO CONJUNTO DE TESTE")
        print("="*50)
        
        todas_predicoes, todos_rotulos, todas_probabilidades = treinador.avaliar_modelo(
            carregador_teste=carregador_teste,
            classes_nomes=config['modelo']['classes']
        )
    
    # Plotar histórico de treinamento
    if historico:
        treinador.plotar_historico_treinamento()
    
    # Salvar modelo
    caminho_modelo = config['caminhos']['modelo_salvo']
    treinador.salvar_modelo(caminho_modelo)
    
    print("\n" + "="*60)
    print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    
    if not usar_dados_reais:
        print("\n⚠️  AVISO: Modelo treinado com dados de exemplo")
        print("Para melhor desempenho, adicione dados reais em:")
        print("  dados/brutos/bronquite/")
        print("  dados/brutos/pneumonia/")
        print("  dados/brutos/normal/")
    
    print("="*60)


if __name__ == "__main__":
    main()