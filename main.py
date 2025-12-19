"""
Arquivo principal do sistema de análise de tosse
Ponto de entrada para todas as funcionalidades
"""

import argparse
import sys
import os
from pathlib import Path

# Adicionar diretório src ao path
sys.path.append(str(Path(__file__).parent / 'src'))

def mostrar_banner():
    """Exibe banner do sistema"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║     SISTEMA DE ANÁLISE DE TOSSE - PNEUMONIA & BRONQUITE      ║
    ║                                                              ║
    ║        Classificação Automática de Sons de Tosse             ║
    ║          usando Redes Neurais Convolucionais                ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    
    ⚠️  AVISO IMPORTANTE:
    Este sistema é uma ferramenta de auxílio diagnóstico e
    NÃO substitui a avaliação de um profissional de saúde.
    """
    print(banner)

def modo_treinamento(config_path=None):
    """Executa o modo de treinamento do modelo"""
    try:
        from treinar_modelo import main as treinar_main
        print("\n🔧 MODO: TREINAMENTO DO MODELO")
        print("="*50)
        treinar_main()
    except ImportError as e:
        print(f"Erro ao importar módulo de treinamento: {e}")
        print("Verifique se o arquivo treinar_modelo.py existe.")
        sys.exit(1)

def modo_predicao(arquivo_audio=None, gravar=False):
    """Executa o modo de predição"""
    try:
        from src.inferencia.preditor import PreditorTosse
        from src.utilidades import verificar_dispositivo
        
        print("\n🔍 MODO: PREDIÇÃO/ANÁLISE")
        print("="*50)
        
        # Verificar dispositivo
        dispositivo = verificar_dispositivo()
        
        # Inicializar preditor
        print("\n📊 Inicializando sistema de análise...")
        preditor = PreditorTosse()
        
        if arquivo_audio:
            # Analisar arquivo de áudio
            if os.path.exists(arquivo_audio):
                resultado = preditor.prever_arquivo_audio(arquivo_audio)
                preditor.exibir_resultado(resultado)
            else:
                print(f"❌ Arquivo não encontrado: {arquivo_audio}")
                sys.exit(1)
                
        elif gravar:
            # Gravar e analisar em tempo real
            resultado = preditor.testar_com_audio_exemplo(duracao=3.0)
            if resultado:
                preditor.exibir_resultado(resultado)
                
        else:
            # Modo interativo
            print("\n🎯 Escolha uma opção:")
            print("  1. Analisar arquivo de áudio existente")
            print("  2. Gravar áudio em tempo real")
            print("  3. Testar com áudio de exemplo")
            
            opcao = input("\nOpção (1-3): ").strip()
            
            if opcao == '1':
                arquivo = input("Caminho para o arquivo de áudio (.wav): ").strip()
                if os.path.exists(arquivo):
                    resultado = preditor.prever_arquivo_audio(arquivo)
                    preditor.exibir_resultado(resultado)
                else:
                    print(f"❌ Arquivo não encontrado: {arquivo}")
                    
            elif opcao == '2':
                resultado = preditor.testar_com_audio_exemplo(duracao=3.0)
                if resultado:
                    preditor.exibir_resultado(resultado)
                    
            elif opcao == '3':
                # Criar áudio de exemplo simulado
                import numpy as np
                import tempfile
                import soundfile as sf
                
                # Gerar áudio de exemplo
                taxa_amostragem = 16000
                duracao = 3.0
                t = np.linspace(0, duracao, int(taxa_amostragem * duracao))
                
                # Simular padrão de tosse
                audio_exemplo = np.random.randn(len(t)) * 0.1
                for i in range(3):
                    inicio = int(0.5 * i * taxa_amostragem)
                    fim = inicio + int(0.2 * taxa_amostragem)
                    audio_exemplo[inicio:fim] += np.sin(2 * np.pi * 500 * t[inicio:fim]) * 0.5
                
                audio_exemplo = audio_exemplo / np.max(np.abs(audio_exemplo))
                
                # Salvar e analisar
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                    sf.write(tmp.name, audio_exemplo, taxa_amostragem)
                    resultado = preditor.prever_arquivo_audio(tmp.name)
                    preditor.exibir_resultado(resultado)
                
                os.unlink(tmp.name)
                
            else:
                print("❌ Opção inválida!")
                
    except ImportError as e:
        print(f"Erro ao importar módulos: {e}")
        print("Certifique-se de que todas as dependências estão instaladas.")
        sys.exit(1)

def modo_preprocessamento(diretorio_entrada, diretorio_saida):
    """Executa o modo de pré-processamento em lote"""
    try:
        from src.preprocessamento.processador_audio import ProcessadorAudio
        from src.utilidades import criar_diretorios
        
        print("\n🔄 MODO: PRÉ-PROCESSAMENTO EM LOTE")
        print("="*50)
        
        if not os.path.exists(diretorio_entrada):
            print(f"❌ Diretório de entrada não encontrado: {diretorio_entrada}")
            sys.exit(1)
        
        # Criar diretório de saída se não existir
        os.makedirs(diretorio_saida, exist_ok=True)
        
        # Inicializar processador
        processador = ProcessadorAudio(taxa_amostragem=16000)
        
        # Processar arquivos
        arquivos_processados = 0
        formatos_suportados = ['.wav', '.mp3', '.flac', '.m4a']
        
        for formato in formatos_suportados:
            for arquivo in Path(diretorio_entrada).glob(f'*{formato}'):
                print(f"\n📂 Processando: {arquivo.name}")
                
                try:
                    # Definir caminho de saída
                    nome_base = arquivo.stem
                    caminho_saida = os.path.join(diretorio_saida, f"{nome_base}_processado.npy")
                    
                    # Processar arquivo
                    dados = processador.preprocessar_arquivo(str(arquivo), caminho_saida)
                    
                    print(f"  ✅ Salvo em: {caminho_saida}")
                    print(f"  📊 Formato espectrograma: {dados['espectrograma'].shape}")
                    print(f"  🔢 Número de MFCCs: {dados['mfcc'].shape[0]}")
                    
                    arquivos_processados += 1
                    
                except Exception as e:
                    print(f"  ❌ Erro ao processar {arquivo.name}: {e}")
        
        print(f"\n✅ Processamento concluído!")
        print(f"   Total de arquivos processados: {arquivos_processados}")
        print(f"   Saída salva em: {diretorio_saida}")
        
    except ImportError as e:
        print(f"Erro: {e}")
        sys.exit(1)

def modo_avaliacao(caminho_modelo=None):
    """Executa modo de avaliação detalhada do modelo"""
    try:
        from src.treinamento.treinador import TreinadorModeloTosse
        from src.modelos.modelo_cnn import CNNClassificadorTosse
        import torch
        from src.utilidades import carregar_configuracao
        
        print("\n📈 MODO: AVALIAÇÃO DO MODELO")
        print("="*50)
        
        # Carregar configuração
        config = carregar_configuracao()
        
        # Caminho do modelo
        if caminho_modelo is None:
            caminho_modelo = config['caminhos']['modelo_salvo']
        
        if not os.path.exists(caminho_modelo):
            print(f"❌ Modelo não encontrado: {caminho_modelo}")
            print("Execute o treinamento primeiro: python main.py --treinar")
            sys.exit(1)
        
        # Carregar modelo
        modelo = CNNClassificadorTosse(
            altura_entrada=config['modelo']['altura_espectrograma'],
            largura_entrada=config['modelo']['largura_espectrograma'],
            num_classes=len(config['modelo']['classes'])
        )
        
        treinador = TreinadorModeloTosse(modelo)
        
        if not treinador.carregar_modelo(caminho_modelo):
            print("❌ Falha ao carregar modelo")
            sys.exit(1)
        
        print(f"✅ Modelo carregado: {caminho_modelo}")
        print(f"📊 Classes: {config['modelo']['classes']}")
        
        # Criar dados de teste
        from torch.utils.data import TensorDataset, DataLoader
        
        num_amostras = 50
        altura = config['modelo']['altura_espectrograma']
        largura = config['modelo']['largura_espectrograma']
        
        dados_teste = torch.randn(num_amostras, 1, altura, largura)
        rotulos_teste = torch.randint(0, len(config['modelo']['classes']), (num_amostras,))
        
        dataset_teste = TensorDataset(dados_teste, rotulos_teste)
        carregador_teste = DataLoader(dataset_teste, batch_size=16, shuffle=False)
        
        # Avaliar
        print("\n🧪 Executando avaliação...")
        todas_predicoes, todos_rotulos, todas_probabilidades = treinador.avaliar_modelo(
            carregador_teste=carregador_teste,
            classes_nomes=config['modelo']['classes']
        )
        
        # Plotar histórico se disponível
        if treinador.historico:
            treinador.plotar_historico_treinamento()
            print("📈 Gráficos salvos em: resultados/")
        
    except Exception as e:
        print(f"❌ Erro na avaliação: {e}")
        import traceback
        traceback.print_exc()

def modo_sistema():
    """Mostra informações do sistema"""
    try:
        from src.utilidades import imprimir_informacoes_sistema, verificar_dispositivo
        
        print("\n💻 MODO: INFORMAÇÕES DO SISTEMA")
        print("="*50)
        
        imprimir_informacoes_sistema()
        
    except Exception as e:
        print(f"Erro: {e}")

def modo_ajuda():
    """Mostra ajuda do sistema"""
    ajuda = """
    📖 AJUDA - SISTEMA DE ANÁLISE DE TOSSE
    
    USO:
      python main.py [COMANDO] [OPÇÕES]
    
    COMANDOS PRINCIPAIS:
      --treinar          Treinar o modelo CNN
      --prever           Analisar som de tosse
      --preprocessar     Pré-processar áudios em lote
      --avaliar          Avaliar modelo treinado
      --sistema          Mostrar informações do sistema
      --ajuda            Mostrar esta ajuda
    
    OPÇÕES PARA PREVISÃO:
      --arquivo FILE     Analisar arquivo de áudio específico
      --gravar           Gravar áudio em tempo real
    
    OPÇÕES PARA PRÉ-PROCESSAMENTO:
      --entrada DIR      Diretório de entrada (áudios originais)
      --saida DIR        Diretório de saída (áudios processados)
    
    EXEMPLOS:
      python main.py --treinar
      python main.py --prever --arquivo tosse.wav
      python main.py --prever --gravar
      python main.py --preprocessar --entrada dados/ --saida processados/
      python main.py --avaliar
      python main.py --sistema
    
    CONFIGURAÇÃO:
      Edite o arquivo: configuracoes/config.yaml
    
    DEPENDÊNCIAS:
      pip install -r requisitos.txt
    """
    print(ajuda)

def main():
    """Função principal"""
    parser = argparse.ArgumentParser(
        description='Sistema de análise de tosse para pneumonia e bronquite',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False
    )
    
    # Adicionar argumentos
    parser.add_argument('--treinar', action='store_true', help='Treinar o modelo CNN')
    parser.add_argument('--prever', action='store_true', help='Analisar som de tosse')
    parser.add_argument('--preprocessar', action='store_true', help='Pré-processar áudios em lote')
    parser.add_argument('--avaliar', action='store_true', help='Avaliar modelo treinado')
    parser.add_argument('--sistema', action='store_true', help='Mostrar informações do sistema')
    parser.add_argument('--ajuda', action='store_true', help='Mostrar ajuda')
    
    # Opções específicas
    parser.add_argument('--arquivo', type=str, help='Arquivo de áudio para análise')
    parser.add_argument('--gravar', action='store_true', help='Gravar áudio em tempo real')
    parser.add_argument('--entrada', type=str, help='Diretório de entrada para pré-processamento')
    parser.add_argument('--saida', type=str, help='Diretório de saída para pré-processamento')
    parser.add_argument('--modelo', type=str, help='Caminho para modelo específico')
    
    args = parser.parse_args()
    
    # Mostrar banner
    mostrar_banner()
    
    # Executar comando baseado nos argumentos
    if args.ajuda or len(sys.argv) == 1:
        modo_ajuda()
        
    elif args.treinar:
        modo_treinamento()
        
    elif args.prever:
        modo_predicao(arquivo_audio=args.arquivo, gravar=args.gravar)
        
    elif args.preprocessar:
        if not args.entrada or not args.saida:
            print("❌ Erro: Para pré-processamento, especifique --entrada e --saida")
            print("Exemplo: python main.py --preprocessar --entrada dados/ --saida processados/")
            sys.exit(1)
        modo_preprocessamento(args.entrada, args.saida)
        
    elif args.avaliar:
        modo_avaliacao(args.modelo)
        
    elif args.sistema:
        modo_sistema()
        
    else:
        print("❌ Comando não reconhecido. Use --ajuda para ver opções.")

if __name__ == "__main__":
    main()