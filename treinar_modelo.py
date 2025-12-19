"""
Script principal SIMPLIFICADO para treinar o modelo de classificação de tosse
Usa os módulos já existentes: gerenciador_dados.py, processador_audio.py, etc.
"""

import os
import sys
import torch

# Adicionar diretório src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Importar módulos do projeto
from modelos.modelo_cnn import CNNClassificadorTosse
from treinamento.treinador import TreinadorModeloTosse
from utilidades import carregar_configuracao, definir_semente
from dados.gerenciador_dados import GerenciadorDadosTosse


def main():
    """Função principal - SIMPLES e DIRETA"""
    print("="*70)
    print("SISTEMA DE CLASSIFICAÇÃO DE TOSSE - TREINAMENTO")
    print("="*70)
    
    # 1. Carregar configuração
    config = carregar_configuracao()
    
    # 2. Definir semente para reprodutibilidade
    definir_semente(config['treinamento']['sementes_aleatorias'])
    
    # 3. Inicializar gerenciador de dados (já faz tudo)
    print("\n📂 Inicializando gerenciador de dados...")
    gerenciador = GerenciadorDadosTosse()
    
    # 4. Escanear dados brutos e gerar CSV
    print("\n🔍 Escaneando dados brutos...")
    df = gerenciador.escanear_dados_brutos()
    
    if df.empty:
        print("\n❌ NENHUM DADO ENCONTRADO!")
        print("\nPor favor, coloque arquivos .wav em:")
        print("  dados/brutos/bronquite/")
        print("  dados/brutos/pneumonia/")
        print("  dados/brutos/normal/")
        print("\nOu crie dados de exemplo com:")
        print("  python scripts/criar_dataset_exemplo.py")
        return
    
    print(f"\n✅ Dados encontrados: {len(df)} arquivos")
    print("\n📊 Distribuição:")
    print(df['classe'].value_counts().to_string())
    
    # 5. Carregar processador de áudio (do módulo)
    from preprocessamento.processador_audio import ProcessadorAudio
    processador = ProcessadorAudio(
        taxa_amostragem=config['preprocessamento']['taxa_amostragem']
    )
    
    # 6. Preparar dataset (usando o método do gerenciador)
    print("\n🔄 Preparando dataset...")
    datasets = gerenciador.preparar_dataset(processador)
    
    if not datasets:
        print("❌ Falha ao preparar dataset")
        return
    
    # 7. Criar DataLoaders (usando o método do gerenciador)
    print("\n🔧 Criando DataLoaders...")
    dataloaders = gerenciador.criar_dataloaders(
        batch_size=config['treinamento']['tamanho_lote']
    )
    
    if 'treino' not in dataloaders:
        print("❌ Falha ao criar DataLoaders")
        return
    
    print(f"\n✅ Dados preparados com sucesso!")
    print(f"   Treino: {len(dataloaders.get('treino').dataset)} amostras")
    print(f"   Validação: {len(dataloaders.get('validacao').dataset)} amostras")
    print(f"   Teste: {len(dataloaders.get('teste').dataset)} amostras")
    
    # 8. Criar modelo CNN
    print("\n🧠 Criando modelo CNN...")
    modelo = CNNClassificadorTosse(
        altura_entrada=config['modelo']['altura_espectrograma'],
        largura_entrada=config['modelo']['largura_espectrograma'],
        num_classes=len(config['modelo']['classes'])
    )
    
    print(f"   Arquitetura: {modelo.__class__.__name__}")
    print(f"   Parâmetros: {sum(p.numel() for p in modelo.parameters()):,}")
    print(f"   Classes: {config['modelo']['classes']}")
    
    # 9. Criar treinador
    treinador = TreinadorModeloTosse(modelo)
    treinador.configurar_otimizador(
        taxa_aprendizagem=config['treinamento']['taxa_aprendizagem']
    )
    
    # 10. Treinar modelo
    print(f"\n🚀 INICIANDO TREINAMENTO")
    print("="*50)
    print(f"Épocas: {config['treinamento']['epocas']}")
    print(f"Batch size: {config['treinamento']['tamanho_lote']}")
    print(f"Learning rate: {config['treinamento']['taxa_aprendizagem']}")
    print(f"Dispositivo: {treinador.dispositivo}")
    
    historico = treinador.treinar(
        carregador_treino=dataloaders['treino'],
        carregador_validacao=dataloaders['validacao'],
        epocas=config['treinamento']['epocas']
    )
    
    # 11. Avaliar no teste
    if 'teste' in dataloaders:
        print(f"\n📊 AVALIANDO NO CONJUNTO DE TESTE")
        print("="*50)
        
        treinador.avaliar_modelo(
            carregador_teste=dataloaders['teste'],
            classes_nomes=config['modelo']['classes']
        )
    
    # 12. Plotar histórico
    if historico:
        treinador.plotar_historico_treinamento()
    
    # 13. Salvar modelo
    caminho_modelo = config['caminhos']['modelo_salvo']
    treinador.salvar_modelo(caminho_modelo)
    
    print("\n" + "="*70)
    print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("\n🎯 Para testar o modelo:")
    print("   python main.py --prever --gravar")
    print("="*70)


if __name__ == "__main__":
    main()
