"""
Script para preparar e organizar dados manualmente
COM GERAÇÃO AUTOMÁTICA DE RÓTULOS
"""

import os
import shutil
import glob
from pathlib import Path
import pandas as pd
import soundfile as sf
from datetime import datetime


def criar_estrutura():
    """Cria estrutura de diretórios para dados"""
    estrutura = {
        'dados/brutos/bronquite': 'Arquivos de tosse com bronquite',
        'dados/brutos/pneumonia': 'Arquivos de tosse com pneumonia',
        'dados/brutos/normal': 'Arquivos de tosse normal/saudável',
        'dados/processados/treino': 'Dados processados para treino',
        'dados/processados/validacao': 'Dados processados para validação',
        'dados/processados/teste': 'Dados processados para teste',
        'dados/metadados': 'Metadados e estatísticas'
    }
    
    print("Criando estrutura de diretórios...")
    print("="*50)
    
    for diretorio, descricao in estrutura.items():
        Path(diretorio).mkdir(parents=True, exist_ok=True)
        print(f"✓ {diretorio:30s} - {descricao}")
    
    # Criar arquivo README nos diretórios
    readme_content = """# Diretório de Dados de Áudio

## Instruções:
1. Coloque arquivos de áudio de tosse neste diretório
2. Formatos suportados: .wav, .mp3, .flac, .m4a, .ogg
3. Recomendado: .wav com 16kHz, mono, 16-bit
4. Nomeie os arquivos de forma descritiva

## Recomendações:
- Duração: 2-5 segundos por áudio
- Qualidade: Evite ruídos altos de fundo
- Consistência: Mantenha taxa de amostragem em 16000 Hz

O sistema automaticamente detectará e processará os arquivos.
"""
    
    for classe in ['bronquite', 'pneumonia', 'normal']:
        readme_path = f'dados/brutos/{classe}/LEIAME.txt'
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(readme_content)
    
    print("\n✅ Estrutura criada com sucesso!")
    print("\n📁 Agora adicione seus arquivos de áudio em:")
    print("   dados/brutos/bronquite/")
    print("   dados/brutos/pneumonia/")
    print("   dados/brutos/normal/")
    
    # Verificar se já existem arquivos e gerar rótulos
    gerar_rotulos_csv()


def gerar_rotulos_csv():
    """Gera arquivo CSV de rótulos baseado nos arquivos existentes"""
    print("\n📊 Gerando arquivo de rótulos...")
    print("="*50)
    
    dados = []
    classes = ['bronquite', 'pneumonia', 'normal']
    formatos_suportados = ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
    arquivos_processados = 0
    
    for classe in classes:
        diretorio_classe = Path(f'dados/brutos/{classe}')
        
        if not diretorio_classe.exists():
            continue
        
        for formato in formatos_suportados:
            for arquivo in diretorio_classe.glob(f'*{formato}'):
                try:
                    # Obter metadados do arquivo
                    nome_arquivo = arquivo.name
                    caminho_completo = str(arquivo.absolute())
                    
                    # Tentar obter informações do áudio
                    try:
                        info = sf.info(arquivo)
                        duracao = info.duration
                        taxa_amostragem = info.samplerate
                        canais = info.channels
                        tamanho_bytes = arquivo.stat().st_size
                    except:
                        # Se não conseguir ler metadados, usar valores padrão
                        duracao = 0.0
                        taxa_amostragem = 16000
                        canais = 1
                        tamanho_bytes = 0
                    
                    # Data de modificação
                    data_modificacao = datetime.fromtimestamp(
                        arquivo.stat().st_mtime
                    ).strftime('%Y-%m-%d %H:%M:%S')
                    
                    # Adicionar aos dados
                    dados.append({
                        'arquivo': nome_arquivo,
                        'classe': classe,
                        'caminho_completo': caminho_completo,
                        'duracao': duracao,
                        'taxa_amostragem': taxa_amostragem,
                        'canais': canais,
                        'tamanho_bytes': tamanho_bytes,
                        'gravado_em': data_modificacao,
                        'observacoes': ''
                    })
                    
                    arquivos_processados += 1
                    
                    if arquivos_processados % 10 == 0:
                        print(f"  Processados: {arquivos_processados} arquivos...")
                        
                except Exception as e:
                    print(f"  ⚠️  Erro ao processar {arquivo}: {e}")
    
    if dados:
        # Criar DataFrame
        df = pd.DataFrame(dados)
        
        # Ordenar por classe e arquivo
        df = df.sort_values(['classe', 'arquivo']).reset_index(drop=True)
        
        # Salvar CSV
        caminho_csv = 'dados/rotulos.csv'
        df.to_csv(caminho_csv, index=False, encoding='utf-8')
        
        print(f"\n✅ Arquivo de rótulos criado: {caminho_csv}")
        print(f"   Total de arquivos catalogados: {len(df)}")
        
        # Mostrar resumo
        print("\n📈 Resumo por classe:")
        for classe in classes:
            count = len(df[df['classe'] == classe])
            if count > 0:
                print(f"   {classe:12s}: {count:3d} arquivos")
        
        # Salvar estatísticas
        salvar_estatisticas(df)
        
    else:
        print("⚠️  Nenhum arquivo de áudio encontrado para catalogar!")
        print("\nAdicione arquivos de áudio em:")
        print("  dados/brutos/bronquite/")
        print("  dados/brutos/pneumonia/")
        print("  dados/brutos/normal/")


def salvar_estatisticas(df):
    """Salva estatísticas dos dados em JSON"""
    import json
    
    if df.empty:
        return
    
    estatisticas = {
        'total_arquivos': int(len(df)),
        'por_classe': df['classe'].value_counts().to_dict(),
        'duracao_total_segundos': float(df['duracao'].sum()),
        'duracao_media_segundos': float(df['duracao'].mean()),
        'duracao_minima_segundos': float(df['duracao'].min()),
        'duracao_maxima_segundos': float(df['duracao'].max()),
        'taxas_amostragem_unicas': list(df['taxa_amostragem'].unique()),
        'canais_unicos': list(df['canais'].unique()),
        'periodo_coleta': {
            'inicio': df['gravado_em'].min(),
            'fim': df['gravado_em'].max()
        }
    }
    
    caminho_estatisticas = 'dados/metadados/estatisticas.json'
    with open(caminho_estatisticas, 'w', encoding='utf-8') as f:
        json.dump(estatisticas, f, indent=2, ensure_ascii=False)
    
    print(f"📊 Estatísticas salvas em: {caminho_estatisticas}")


def verificar_dados():
    """Verifica se existem dados nos diretórios e gera relatório"""
    print("\n🔍 Verificando dados existentes...")
    print("="*50)
    
    # Primeiro, atualizar o CSV de rótulos
    gerar_rotulos_csv()
    
    # Carregar dados do CSV
    caminho_csv = 'dados/rotulos.csv'
    if not os.path.exists(caminho_csv):
        print("❌ Arquivo de rótulos não encontrado!")
        return
    
    try:
        df = pd.read_csv(caminho_csv, encoding='utf-8')
    except:
        print("❌ Erro ao ler arquivo de rótulos!")
        return
    
    if df.empty:
        print("⚠️  Nenhum dado catalogado!")
        return
    
    # Exibir relatório detalhado
    print("\n📋 RELATÓRIO DE DADOS")
    print("="*50)
    
    print(f"\n📊 Total de arquivos: {len(df)}")
    
    print("\n📈 Distribuição por classe:")
    for classe in ['bronquite', 'pneumonia', 'normal']:
        count = len(df[df['classe'] == classe])
        percentual = (count / len(df)) * 100 if len(df) > 0 else 0
        status = "✅" if count > 0 else "❌"
        print(f"{status} {classe:12s}: {count:3d} arquivos ({percentual:.1f}%)")
    
    print("\n⏱️  Estatísticas de duração:")
    print(f"  Média: {df['duracao'].mean():.2f} segundos")
    print(f"  Mínima: {df['duracao'].min():.2f} segundos")
    print(f"  Máxima: {df['duracao'].max():.2f} segundos")
    
    print("\n🎚️  Configurações de áudio:")
    print(f"  Taxa de amostragem mais comum: {df['taxa_amostragem'].mode()[0]} Hz")
    print(f"  Número de canais: {df['canais'].mode()[0]} (1=mono, 2=estéreo)")
    
    # Verificar problemas
    problemas = []
    
    # Verificar balanceamento
    counts = df['classe'].value_counts()
    if counts.std() > counts.mean() * 0.5:
        problemas.append("❌ Desbalanceamento significativo entre classes")
    
    # Verificar duração
    if (df['duracao'] < 1.0).any():
        problemas.append("⚠️  Alguns áudios são muito curtos (< 1 segundo)")
    
    if (df['duracao'] > 10.0).any():
        problemas.append("⚠️  Alguns áudios são muito longos (> 10 segundos)")
    
    # Verificar taxa de amostragem
    taxas_unicas = df['taxa_amostragem'].unique()
    if len(taxas_unicas) > 2:
        problemas.append(f"⚠️  Múltiplas taxas de amostragem: {taxas_unicas}")
    
    # Exibir problemas se houver
    if problemas:
        print("\n🚨 PROBLEMAS DETECTADOS:")
        for problema in problemas:
            print(f"  {problema}")
    
    # Recomendações
    print("\n💡 RECOMENDAÇÕES:")
    total_arquivos = len(df)
    
    if total_arquivos < 30:
        print("  🔴 MUITO POUCOS DADOS: Adicione mais arquivos de áudio")
        print("     Mínimo recomendado: 50 por classe (150 total)")
    elif total_arquivos < 100:
        print("  🟡 DADOS LIMITADOS: Considere adicionar mais arquivos")
        print("     Ideal: 100-200 por classe")
    else:
        print("  🟢 VOLUME ADEQUADO: Pode prosseguir com treinamento")
    
    if len(counts) < 3:
        print("  ⚠️  FALTANDO CLASSES: Nem todas as 3 classes têm dados")
    
    print(f"\n✅ Arquivo de rótulos: {caminho_csv}")
    print(f"📊 Estatísticas: dados/metadados/estatisticas.json")


def organizar_arquivos_existentes(diretorio_origem):
    """Organiza arquivos existentes na estrutura correta"""
    print(f"\n📂 Organizando arquivos de: {diretorio_origem}")
    print("="*50)
    
    # Mapeamento de palavras-chave para classes
    mapeamento = {
        'bronquite': ['br', 'bronquite', 'brônqu', 'bronqu', 'bronc'],
        'pneumonia': ['pn', 'pneumonia', 'pneumo', 'pulm', 'pneum'],
        'normal': ['nm', 'normal', 'saudavel', 'healthy', 'saud', 'norm']
    }
    
    formatos = ['*.wav', '*.mp3', '*.flac', '*.m4a', '*.ogg', '*.WAV', '*.MP3']
    arquivos_processados = 0
    arquivos_nao_classificados = []
    
    for formato in formatos:
        # Buscar recursivamente
        padrao_busca = os.path.join(diretorio_origem, "**", formato)
        for arquivo in glob.glob(padrao_busca, recursive=True):
            try:
                nome_arquivo = os.path.basename(arquivo)
                nome_lower = nome_arquivo.lower()
                
                # Tentar identificar classe pelo nome do arquivo
                classe_destino = None
                
                for classe, palavras_chave in mapeamento.items():
                    for palavra in palavras_chave:
                        if palavra in nome_lower:
                            classe_destino = classe
                            break
                    if classe_destino:
                        break
                
                # Se não encontrou pelo nome, tentar pelo diretório
                if not classe_destino:
                    caminho_pai = os.path.dirname(arquivo).lower()
                    for classe, palavras_chave in mapeamento.items():
                        for palavra in palavras_chave:
                            if palavra in caminho_pai:
                                classe_destino = classe
                                break
                        if classe_destino:
                            break
                
                if classe_destino is None:
                    arquivos_nao_classificados.append(arquivo)
                    continue
                
                # Criar nome único para destino
                extensao = os.path.splitext(nome_arquivo)[1]
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                nome_destino = f"{classe_destino}_{timestamp}_{arquivos_processados:04d}{extensao}"
                
                # Caminho de destino
                caminho_destino = os.path.join('dados/brutos', classe_destino, nome_destino)
                
                # Copiar arquivo
                shutil.copy2(arquivo, caminho_destino)
                arquivos_processados += 1
                
                print(f"  ✅ {nome_arquivo:40s} → {classe_destino:12s}")
                
            except Exception as e:
                print(f"  ❌ Erro ao processar {arquivo}: {e}")
    
    # Resumo
    print(f"\n✅ Organização concluída!")
    print(f"   Arquivos classificados: {arquivos_processados}")
    
    if arquivos_nao_classificados:
        print(f"\n⚠️  Arquivos não classificados ({len(arquivos_nao_classificados)}):")
        for arquivo in arquivos_nao_classificados[:10]:  # Mostrar apenas os primeiros 10
            print(f"   - {os.path.basename(arquivo)}")
        
        if len(arquivos_nao_classificados) > 10:
            print(f"   ... e mais {len(arquivos_nao_classificados) - 10} arquivos")
        
        # Salvar lista de arquivos não classificados
        with open('dados/metadados/nao_classificados.txt', 'w', encoding='utf-8') as f:
            f.write("Arquivos não classificados automaticamente:\n")
            f.write("="*60 + "\n")
            for arquivo in arquivos_nao_classificados:
                f.write(f"{arquivo}\n")
        
        print(f"\n📝 Lista completa salva em: dados/metadados/nao_classificados.txt")
        print("   Classifique estes arquivos manualmente movendo para:")
        print("   dados/brutos/bronquite/, pneumonia/ ou normal/")
    
    # Gerar novo CSV de rótulos
    print("\n📊 Atualizando arquivo de rótulos...")
    gerar_rotulos_csv()


def adicionar_arquivo_manual():
    """Adiciona um arquivo específico manualmente"""
    print("\n➕ ADICIONAR ARQUIVO MANUALMENTE")
    print("="*50)
    
    # Solicitar informações
    caminho_arquivo = input("Caminho completo do arquivo de áudio: ").strip()
    
    if not os.path.exists(caminho_arquivo):
        print(f"❌ Arquivo não encontrado: {caminho_arquivo}")
        return
    
    print("\nSelecione a classe:")
    print("  1. Bronquite")
    print("  2. Pneumonia")
    print("  3. Normal")
    
    opcao_classe = input("Opção (1-3): ").strip()
    
    if opcao_classe == '1':
        classe = 'bronquite'
    elif opcao_classe == '2':
        classe = 'pneumonia'
    elif opcao_classe == '3':
        classe = 'normal'
    else:
        print("❌ Opção inválida!")
        return
    
    # Solicitar observações (opcional)
    observacoes = input("Observações (opcional, pressione Enter para pular): ").strip()
    
    # Copiar arquivo
    nome_original = os.path.basename(caminho_arquivo)
    extensao = os.path.splitext(nome_original)[1]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    nome_destino = f"manual_{classe}_{timestamp}{extensao}"
    
    caminho_destino = os.path.join('dados/brutos', classe, nome_destino)
    
    try:
        shutil.copy2(caminho_arquivo, caminho_destino)
        print(f"\n✅ Arquivo copiado para: {caminho_destino}")
        
        # Atualizar CSV de rótulos
        gerar_rotulos_csv()
        
    except Exception as e:
        print(f"❌ Erro ao copiar arquivo: {e}")


def visualizar_rotulos():
    """Visualiza o arquivo de rótulos atual"""
    caminho_csv = 'dados/rotulos.csv'
    
    if not os.path.exists(caminho_csv):
        print(f"❌ Arquivo não encontrado: {caminho_csv}")
        return
    
    try:
        df = pd.read_csv(caminho_csv, encoding='utf-8')
        
        if df.empty:
            print("⚠️  Arquivo de rótulos vazio!")
            return
        
        print(f"\n📋 CONTEÚDO DO ARQUIVO DE RÓTULOS")
        print("="*70)
        print(f"Arquivo: {caminho_csv}")
        print(f"Total de registros: {len(df)}")
        print("="*70)
        
        # Mostrar primeiras linhas
        print("\nPrimeiras 10 entradas:")
        print(df.head(10).to_string(index=False))
        
        # Mostrar últimas linhas
        print("\nÚltimas 10 entradas:")
        print(df.tail(10).to_string(index=False))
        
        # Estatísticas rápidas
        print("\n📊 ESTATÍSTICAS RÁPIDAS:")
        print(f"Classes presentes: {df['classe'].unique().tolist()}")
        print(f"Contagem por classe:")
        print(df['classe'].value_counts().to_string())
        
    except Exception as e:
        print(f"❌ Erro ao ler arquivo CSV: {e}")


if __name__ == "__main__":
    print("="*70)
    print("FERRAMENTA DE GERENCIAMENTO DE DADOS - ANÁLISE DE TOSSE")
    print("="*70)
    
    while True:
        print("\n📋 MENU PRINCIPAL:")
        print("="*50)
        print("1. Criar estrutura de diretórios")
        print("2. Verificar dados existentes")
        print("3. Organizar arquivos de um diretório")
        print("4. Adicionar arquivo manualmente")
        print("5. Visualizar arquivo de rótulos")
        print("6. Gerar/Atualizar arquivo de rótulos")
        print("7. Sair")
        
        opcao = input("\nEscolha uma opção (1-7): ").strip()
        
        if opcao == '1':
            criar_estrutura()
        elif opcao == '2':
            verificar_dados()
        elif opcao == '3':
            origem = input("Diretório de origem (com arquivos para organizar): ").strip()
            if os.path.exists(origem):
                organizar_arquivos_existentes(origem)
            else:
                print(f"❌ Diretório não encontrado: {origem}")
        elif opcao == '4':
            adicionar_arquivo_manual()
        elif opcao == '5':
            visualizar_rotulos()
        elif opcao == '6':
            gerar_rotulos_csv()
        elif opcao == '7':
            print("\n👋 Saindo... Até logo!")
            break
        else:
            print("❌ Opção inválida! Tente novamente.")