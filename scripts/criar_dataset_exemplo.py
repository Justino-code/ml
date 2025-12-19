"""
Script para criar um dataset de exemplo para testes
Gera arquivos de áudio sintéticos para bronquite, pneumonia e normal
"""

import os
import numpy as np
import soundfile as sf
from pathlib import Path
import pandas as pd
import librosa
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class CriadorDatasetExemplo:
    """Cria dataset de exemplo com áudios sintéticos de tosse"""
    
    def __init__(self, num_amostras_por_classe=50):
        """
        Inicializa criador de dataset
        
        Args:
            num_amostras_por_classe: Número de amostras para cada classe
        """
        self.num_amostras_por_classe = num_amostras_por_classe
        self.taxa_amostragem = 16000  # 16kHz
        self.duracao_base = 3.0  # 3 segundos
        
        # Classes
        self.classes = {
            'bronquite': {
                'descricao': 'Tosse com bronquite',
                'caracteristicas': 'tosse produtiva, com catarro'
            },
            'pneumonia': {
                'descricao': 'Tosse com pneumonia',
                'caracteristicas': 'tosse seca, dolorosa, febril'
            },
            'normal': {
                'descricao': 'Tosse normal/saudável',
                'caracteristicas': 'tosse ocasional, clara'
            }
        }
        
        # Diretórios
        self.diretorio_raiz = Path('dados')
        self.diretorio_brutos = self.diretorio_raiz / 'brutos'
        self.diretorio_exemplo = self.diretorio_raiz / 'exemplo'
        
    def criar_estrutura_diretorios(self):
        """Cria estrutura de diretórios para o dataset"""
        print("📁 Criando estrutura de diretórios...")
        
        # Diretórios principais
        diretorios = [
            self.diretorio_brutos,
            self.diretorio_exemplo,
            self.diretorio_exemplo / 'audios_sinteticos',
            self.diretorio_exemplo / 'espectrogramas',
            self.diretorio_exemplo / 'relatorios'
        ]
        
        # Diretórios por classe
        for classe in self.classes.keys():
            diretorios.append(self.diretorio_brutos / classe)
            diretorios.append(self.diretorio_exemplo / 'audios_sinteticos' / classe)
        
        # Criar diretórios
        for diretorio in diretorios:
            diretorio.mkdir(parents=True, exist_ok=True)
            print(f"  ✓ {diretorio}")
        
        print("✅ Estrutura criada com sucesso!")
    
    def gerar_audio_tosse_bronquite(self, indice):
        """Gera áudio sintético de tosse com bronquite"""
        duracao = self.duracao_base + np.random.uniform(-0.5, 0.5)
        t = np.linspace(0, duracao, int(self.taxa_amostragem * duracao))
        
        # Base: ruído branco suavizado
        audio = np.random.randn(len(t)) * 0.05
        
        # Características da tosse com bronquite
        # - Tosse produtiva (com catarro)
        # - Som mais grave
        # - Múltiplos ataques de tosse
        
        # Adicionar ataques de tosse (3-5 tosses)
        num_tosses = np.random.randint(3, 6)
        for i in range(num_tosses):
            inicio = np.random.uniform(0.2 + i*0.5, 0.3 + i*0.5)
            duracao_tosse = np.random.uniform(0.15, 0.25)
            
            # Frequência base mais grave para bronquite
            freq_base = np.random.uniform(80, 150)
            
            # Gerar som da tosse
            inicio_amostra = int(inicio * self.taxa_amostragem)
            fim_amostra = inicio_amostra + int(duracao_tosse * self.taxa_amostragem)
            
            if fim_amostra < len(t):
                # Som de tosse produtiva (com ressonância)
                tt = t[inicio_amostra:fim_amostra] - inicio
                envelope = np.exp(-5 * tt)  # Decaimento
                
                # Componentes de frequência
                component1 = np.sin(2 * np.pi * freq_base * tt)
                component2 = np.sin(2 * np.pi * freq_base * 1.5 * tt) * 0.3
                component3 = np.sin(2 * np.pi * freq_base * 2 * tt) * 0.1
                
                tosse = (component1 + component2 + component3) * envelope
                audio[inicio_amostra:fim_amostra] += tosse * 0.8
        
        # Adicionar som de catarro/respiração pesada
        for i in range(2):
            inicio_respiracao = np.random.uniform(0.1 + i*1.2, 0.2 + i*1.2)
            duracao_respiracao = np.random.uniform(0.3, 0.6)
            
            inicio_amostra = int(inicio_respiracao * self.taxa_amostragem)
            fim_amostra = inicio_amostra + int(duracao_respiracao * self.taxa_amostragem)
            
            if fim_amostra < len(t):
                tt = t[inicio_amostra:fim_amostra] - inicio_respiracao
                respiracao = np.sin(2 * np.pi * 200 * tt) * np.exp(-2 * tt)
                audio[inicio_amostra:fim_amostra] += respiracao * 0.3
        
        # Normalizar
        audio = audio / np.max(np.abs(audio)) * 0.9
        
        return audio, duracao
    
    def gerar_audio_tosse_pneumonia(self, indice):
        """Gera áudio sintético de tosse com pneumonia"""
        duracao = self.duracao_base + np.random.uniform(-0.5, 0.5)
        t = np.linspace(0, duracao, int(self.taxa_amostragem * duracao))
        
        # Base: ruído branco suavizado
        audio = np.random.randn(len(t)) * 0.05
        
        # Características da tosse com pneumonia
        # - Tosse seca e dolorosa
        # - Som mais agudo
        # - Ataques mais espaçados
        
        # Adicionar ataques de tosse (2-4 tosses)
        num_tosses = np.random.randint(2, 5)
        for i in range(num_tosses):
            inicio = np.random.uniform(0.3 + i*0.7, 0.4 + i*0.7)
            duracao_tosse = np.random.uniform(0.1, 0.2)
            
            # Frequência base mais aguda para pneumonia
            freq_base = np.random.uniform(150, 300)
            
            # Gerar som da tosse
            inicio_amostra = int(inicio * self.taxa_amostragem)
            fim_amostra = inicio_amostra + int(duracao_tosse * self.taxa_amostragem)
            
            if fim_amostra < len(t):
                tt = t[inicio_amostra:fim_amostra] - inicio
                envelope = np.exp(-8 * tt)  # Decaimento rápido
                
                # Componentes de frequência (mais agudas)
                component1 = np.sin(2 * np.pi * freq_base * tt)
                component2 = np.sin(2 * np.pi * freq_base * 1.8 * tt) * 0.4
                component3 = np.sin(2 * np.pi * freq_base * 3 * tt) * 0.15
                
                tosse = (component1 + component2 + component3) * envelope
                audio[inicio_amostra:fim_amostra] += tosse * 0.9
        
        # Adicionar som de respiração curta e superficial
        for i in range(3):
            inicio_respiracao = np.random.uniform(0.05 + i*0.9, 0.1 + i*0.9)
            duracao_respiracao = np.random.uniform(0.2, 0.4)
            
            inicio_amostra = int(inicio_respiracao * self.taxa_amostragem)
            fim_amostra = inicio_amostra + int(duracao_respiracao * self.taxa_amostragem)
            
            if fim_amostra < len(t):
                tt = t[inicio_amostra:fim_amostra] - inicio_respiracao
                respiracao = np.sin(2 * np.pi * 400 * tt) * np.exp(-3 * tt)
                audio[inicio_amostra:fim_amostra] += respiracao * 0.2
        
        # Normalizar
        audio = audio / np.max(np.abs(audio)) * 0.9
        
        return audio, duracao
    
    def gerar_audio_tosse_normal(self, indice):
        """Gera áudio sintético de tosse normal/saudável"""
        duracao = self.duracao_base + np.random.uniform(-0.5, 0.5)
        t = np.linspace(0, duracao, int(self.taxa_amostragem * duracao))
        
        # Base: ruído branco muito suave
        audio = np.random.randn(len(t)) * 0.02
        
        # Características da tosse normal
        # - Tosse ocasional
        # - Som claro
        # - Pouca ou nenhuma respiração pesada
        
        # Adicionar ataques de tosse (1-3 tosses)
        num_tosses = np.random.randint(1, 4)
        for i in range(num_tosses):
            inicio = np.random.uniform(0.5 + i*1.0, 0.6 + i*1.0)
            duracao_tosse = np.random.uniform(0.08, 0.15)
            
            # Frequência média
            freq_base = np.random.uniform(120, 220)
            
            # Gerar som da tosse
            inicio_amostra = int(inicio * self.taxa_amostragem)
            fim_amostra = inicio_amostra + int(duracao_tosse * self.taxa_amostragem)
            
            if fim_amostra < len(t):
                tt = t[inicio_amostra:fim_amostra] - inicio
                envelope = np.exp(-6 * tt)  # Decaimento moderado
                
                # Componentes de frequência balanceadas
                component1 = np.sin(2 * np.pi * freq_base * tt)
                component2 = np.sin(2 * np.pi * freq_base * 1.3 * tt) * 0.2
                
                tosse = (component1 + component2) * envelope
                audio[inicio_amostra:fim_amostra] += tosse * 0.7
        
        # Normalizar
        audio = audio / np.max(np.abs(audio)) * 0.9
        
        return audio, duracao
    
    def gerar_audios_classe(self, classe):
        """Gera todos os áudios para uma classe"""
        print(f"\n🎵 Gerando áudios para classe: {classe}")
        
        audios = []
        duracoes = []
        
        for i in range(self.num_amostras_por_classe):
            # Gerar áudio baseado na classe
            if classe == 'bronquite':
                audio, duracao = self.gerar_audio_tosse_bronquite(i)
            elif classe == 'pneumonia':
                audio, duracao = self.gerar_audio_tosse_pneumonia(i)
            else:  # normal
                audio, duracao = self.gerar_audio_tosse_normal(i)
            
            audios.append(audio)
            duracoes.append(duracao)
            
            # Salvar arquivo WAV
            nome_arquivo = f"tosse_{classe}_{i:04d}.wav"
            caminho_arquivo = self.diretorio_brutos / classe / nome_arquivo
            
            sf.write(
                caminho_arquivo,
                audio,
                self.taxa_amostragem,
                subtype='PCM_16'
            )
            
            # Salvar também na pasta de exemplo
            caminho_exemplo = self.diretorio_exemplo / 'audios_sinteticos' / classe / nome_arquivo
            sf.write(
                caminho_exemplo,
                audio,
                self.taxa_amostragem,
                subtype='PCM_16'
            )
            
            if (i + 1) % 10 == 0:
                print(f"  Gerados: {i + 1}/{self.num_amostras_por_classe}")
        
        print(f"✅ {self.num_amostras_por_classe} áudios gerados para {classe}")
        return audios, duracoes
    
    def criar_rotulos_csv(self):
        """Cria arquivo CSV de rótulos com metadados"""
        print("\n📊 Criando arquivo de rótulos...")
        
        dados = []
        data_base = datetime.now() - timedelta(days=30)
        
        for classe in self.classes.keys():
            for i in range(self.num_amostras_por_classe):
                nome_arquivo = f"tosse_{classe}_{i:04d}.wav"
                caminho_completo = str((self.diretorio_brutos / classe / nome_arquivo).absolute())
                
                # Gerar data aleatória nos últimos 30 dias
                dias_atras = np.random.randint(0, 30)
                horas_atras = np.random.randint(0, 24)
                data_gravacao = data_base + timedelta(days=dias_atras, hours=horas_atras)
                
                # Metadados
                duracao = 3.0 + np.random.uniform(-0.5, 0.5)
                tamanho_bytes = int(duracao * self.taxa_amostragem * 2)  # 16-bit = 2 bytes
                
                # Observações baseadas na classe
                if classe == 'bronquite':
                    observacoes = np.random.choice([
                        'tosse produtiva com catarro',
                        'tosse grave com expectoração',
                        'bronquite aguda',
                        'tosse persistente'
                    ])
                elif classe == 'pneumonia':
                    observacoes = np.random.choice([
                        'tosse seca e dolorosa',
                        'tosse febril',
                        'pneumonia bacteriana',
                        'tosse com dor torácica'
                    ])
                else:  # normal
                    observacoes = np.random.choice([
                        'tosse ocasional',
                        'tosse clara',
                        'tosse pós-refeição',
                        'tosse matinal normal'
                    ])
                
                dados.append({
                    'arquivo': nome_arquivo,
                    'classe': classe,
                    'caminho_completo': caminho_completo,
                    'duracao': round(duracao, 2),
                    'taxa_amostragem': self.taxa_amostragem,
                    'canais': 1,
                    'tamanho_bytes': tamanho_bytes,
                    'gravado_em': data_gravacao.strftime('%Y-%m-%d %H:%M:%S'),
                    'observacoes': observacoes
                })
        
        # Criar DataFrame e salvar CSV
        df = pd.DataFrame(dados)
        df = df.sort_values(['classe', 'arquivo']).reset_index(drop=True)
        
        # Salvar CSV principal
        caminho_csv = self.diretorio_raiz / 'rotulos.csv'
        df.to_csv(caminho_csv, index=False, encoding='utf-8')
        print(f"✅ CSV principal salvo: {caminho_csv}")
        
        # Salvar CSV de exemplo
        caminho_csv_exemplo = self.diretorio_exemplo / 'rotulos_exemplo.csv'
        df.to_csv(caminho_csv_exemplo, index=False, encoding='utf-8')
        print(f"✅ CSV de exemplo salvo: {caminho_csv_exemplo}")
        
        return df
    
    def gerar_espectrogramas(self):
        """Gera espectrogramas para visualização"""
        print("\n📈 Gerando espectrogramas para visualização...")
        
        # Selecionar algumas amostras de cada classe
        amostras_por_classe = 3
        
        for classe in self.classes.keys():
            for i in range(amostras_por_classe):
                nome_arquivo = f"tosse_{classe}_{i:04d}.wav"
                caminho_arquivo = self.diretorio_exemplo / 'audios_sinteticos' / classe / nome_arquivo
                
                if not caminho_arquivo.exists():
                    continue
                
                # Carregar áudio
                audio, sr = librosa.load(caminho_arquivo, sr=self.taxa_amostragem)
                
                # Gerar espectrograma Mel
                espectrograma = librosa.feature.melspectrogram(
                    y=audio,
                    sr=sr,
                    n_mels=128,
                    n_fft=2048,
                    hop_length=512
                )
                espectrograma_db = librosa.power_to_db(espectrograma, ref=np.max)
                
                # Plotar
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                plt.plot(audio)
                plt.title(f'Áudio: {classe} - Amostra {i}')
                plt.xlabel('Amostras')
                plt.ylabel('Amplitude')
                
                plt.subplot(1, 2, 2)
                librosa.display.specshow(
                    espectrograma_db,
                    sr=sr,
                    hop_length=512,
                    x_axis='time',
                    y_axis='mel'
                )
                plt.colorbar(format='%+2.0f dB')
                plt.title(f'Espectrograma: {classe}')
                
                plt.tight_layout()
                
                # Salvar figura
                caminho_figura = self.diretorio_exemplo / 'espectrogramas' / f'espectrograma_{classe}_{i:04d}.png'
                plt.savefig(caminho_figura, dpi=150, bbox_inches='tight')
                plt.close()
        
        print(f"✅ Espectrogramas gerados em: {self.diretorio_exemplo / 'espectrogramas'}")
    
    def criar_relatorio_dataset(self):
        """Cria relatório completo do dataset de exemplo"""
        print("\n📋 Criando relatório do dataset...")
        
        relatorio = f"""
        ====================================================
        RELATÓRIO DO DATASET DE EXEMPLO
        ====================================================
        
        Data de criação: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        CONFIGURAÇÃO:
        - Amostras por classe: {self.num_amostras_por_classe}
        - Total de amostras: {self.num_amostras_por_classe * len(self.classes)}
        - Taxa de amostragem: {self.taxa_amostragem} Hz
        - Duração média: {self.duracao_base} segundos
        - Formato: WAV (16-bit PCM)
        
        DISTRIBUIÇÃO:
        """
        
        for classe, info in self.classes.items():
            relatorio += f"""
        {classe.upper()}:
          - Quantidade: {self.num_amostras_por_classe} amostras
          - Descrição: {info['descricao']}
          - Características: {info['caracteristicas']}
            """
        
        relatorio += f"""
        
        ESTRUTURA DE ARQUIVOS:
        - Arquivos de áudio: dados/brutos/{{classe}}/*.wav
        - Arquivos de rótulos: dados/rotulos.csv
        - Dataset de exemplo: dados/exemplo/
        
        CARACTERÍSTICAS SINTÉTICAS:
        
        1. BRONQUITE:
           - Tosse produtiva com múltiplos ataques (3-5)
           - Frequências mais graves (80-150 Hz)
           - Som de catarro/respiração pesada
           - Duração: ~3 segundos
        
        2. PNEUMONIA:
           - Tosse seca e dolorosa (2-4 ataques)
           - Frequências mais agudas (150-300 Hz)
           - Respiração curta e superficial
           - Duração: ~3 segundos
        
        3. NORMAL:
           - Tosse ocasional e clara (1-3 ataques)
           - Frequências médias (120-220 Hz)
           - Pouco ou nenhum ruído de fundo
           - Duração: ~3 segundos
        
        USO:
        Este dataset pode ser usado para:
        1. Testar o pipeline completo do sistema
        2. Desenvolver e depurar modelos
        3. Demonstrar funcionalidades
        4. Testar sem dados reais
        
        AVISO:
        Este é um dataset SINTÉTICO criado para testes.
        Para produção, use dados reais de tosse.
        
        ====================================================
        """
        
        # Salvar relatório
        caminho_relatorio = self.diretorio_exemplo / 'relatorios' / 'relatorio_dataset.txt'
        with open(caminho_relatorio, 'w', encoding='utf-8') as f:
            f.write(relatorio)
        
        print(relatorio)
        print(f"✅ Relatório salvo em: {caminho_relatorio}")
    
    def criar_script_teste(self):
        """Cria script de teste para validar o dataset"""
        script_teste = '''"""
Script para testar o dataset de exemplo
"""

import os
import sys
import pandas as pd
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from pathlib import Path

def testar_dataset():
    """Testa o dataset de exemplo criado"""
    print("🧪 TESTANDO DATASET DE EXEMPLO")
    print("="*50)
    
    # 1. Verificar estrutura
    print("\n1. Verificando estrutura de diretórios...")
    diretorios_necessarios = [
        'dados/brutos/bronquite',
        'dados/brutos/pneumonia', 
        'dados/brutos/normal',
        'dados/exemplo'
    ]
    
    for diretorio in diretorios_necessarios:
        if Path(diretorio).exists():
            print(f"  ✅ {diretorio}")
        else:
            print(f"  ❌ {diretorio}")
            return False
    
    # 2. Verificar arquivo de rótulos
    print("\n2. Verificando arquivo de rótulos...")
    caminho_csv = 'dados/rotulos.csv'
    
    if Path(caminho_csv).exists():
        df = pd.read_csv(caminho_csv, encoding='utf-8')
        print(f"  ✅ {caminho_csv} encontrado")
        print(f"     Total de registros: {len(df)}")
        
        # Verificar distribuição
        print("\n  Distribuição por classe:")
        for classe, count in df['classe'].value_counts().items():
            print(f"    {classe}: {count} amostras")
    else:
        print(f"  ❌ {caminho_csv} não encontrado")
        return False
    
    # 3. Verificar arquivos de áudio
    print("\n3. Verificando arquivos de áudio...")
    classes = ['bronquite', 'pneumonia', 'normal']
    total_audios = 0
    
    for classe in classes:
        diretorio = Path(f'dados/brutos/{classe}')
        arquivos = list(diretorio.glob('*.wav'))
        print(f"  {classe}: {len(arquivos)} arquivos .wav")
        total_audios += len(arquivos)
        
        # Testar um arquivo aleatório
        if arquivos:
            try:
                audio, sr = sf.read(arquivos[0])
                print(f"    ↑ Primeiro arquivo: {arquivos[0].name}")
                print(f"      Taxa: {sr}Hz, Duração: {len(audio)/sr:.2f}s")
            except Exception as e:
                print(f"    ⚠️ Erro ao ler {arquivos[0]}: {e}")
    
    print(f"\n  Total de áudios: {total_audios}")
    
    # 4. Visualizar exemplo
    print("\n4. Visualizando exemplo de áudio...")
    
    # Encontrar um arquivo de cada classe
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    
    for idx, classe in enumerate(classes):
        diretorio = Path(f'dados/brutos/{classe}')
        arquivos = list(diretorio.glob('*.wav'))
        
        if arquivos:
            audio, sr = librosa.load(arquivos[0], sr=None)
            
            # Plotar forma de onda
            axes[idx, 0].plot(audio)
            axes[idx, 0].set_title(f'Áudio: {classe}')
            axes[idx, 0].set_xlabel('Amostras')
            axes[idx, 0].set_ylabel('Amplitude')
            axes[idx, 0].grid(True, alpha=0.3)
            
            # Plotar espectrograma
            D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
            img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=axes[idx, 1])
            axes[idx, 1].set_title(f'Espectrograma: {classe}')
            plt.colorbar(img, ax=axes[idx, 1])
    
    plt.tight_layout()
    plt.savefig('teste_dataset.png', dpi=150, bbox_inches='tight')
    print("  ✅ Gráficos salvos em: teste_dataset.png")
    
    # 5. Testar com o sistema principal
    print("\n5. Testando integração com sistema principal...")
    try:
        sys.path.append('src')
        from dados.gerenciador_dados import GerenciadorDadosTosse
        
        gerenciador = GerenciadorDadosTosse()
        dataloaders = gerenciador.criar_dataloaders(batch_size=4)
        
        if dataloaders:
            print("  ✅ DataLoaders criados com sucesso!")
            for split, loader in dataloaders.items():
                print(f"    {split}: {len(loader.dataset)} amostras")
        else:
            print("  ⚠️  Não foi possível criar DataLoaders")
            
    except Exception as e:
        print(f"  ⚠️  Erro na integração: {e}")
    
    print("\n" + "="*50)
    print("✅ TESTE CONCLUÍDO!")
    print("\nPara usar o dataset:")
    print("  python main.py --treinar")
    print("\nPara testar predição:")
    print("  python main.py --prever --arquivo dados/brutos/bronquite/tosse_bronquite_0000.wav")
    
    return True

if __name__ == "__main__":
    testar_dataset()
'''
        
        # Salvar script
        caminho_script = self.diretorio_exemplo / 'testar_dataset.py'
        with open(caminho_script, 'w', encoding='utf-8') as f:
            f.write(script_teste)
        
        print(f"✅ Script de teste criado: {caminho_script}")
    
    def criar(self):
        """Cria o dataset completo de exemplo"""
        print("="*70)
        print("CRIANDO DATASET DE EXEMPLO PARA TESTES")
        print("="*70)
        
        # 1. Criar estrutura
        self.criar_estrutura_diretorios()
        
        # 2. Gerar áudios para cada classe
        for classe in self.classes.keys():
            self.gerar_audios_classe(classe)
        
        # 3. Criar CSV de rótulos
        df = self.criar_rotulos_csv()
        
        # 4. Gerar espectrogramas
        self.gerar_espectrogramas()
        
        # 5. Criar relatório
        self.criar_relatorio_dataset()
        
        # 6. Criar script de teste
        self.criar_script_teste()
        
        print("\n" + "="*70)
        print("🎉 DATASET DE EXEMPLO CRIADO COM SUCESSO!")
        print("="*70)
        
        print(f"\n📁 ESTRUTURA CRIADA:")
        print(f"  - Áudios brutos: dados/brutos/")
        print(f"  - Dataset exemplo: dados/exemplo/")
        print(f"  - Rótulos: dados/rotulos.csv")
        
        print(f"\n📊 ESTATÍSTICAS:")
        print(f"  - Total de amostras: {self.num_amostras_por_classe * len(self.classes)}")
        print(f"  - Por classe: {self.num_amostras_por_classe} amostras")
        
        print(f"\n🚀 PRÓXIMOS PASSOS:")
        print(f"  1. Testar dataset: python dados/exemplo/testar_dataset.py")
        print(f"  2. Treinar modelo: python main.py --treinar")
        print(f"  3. Testar predição: python main.py --prever --gravar")
        
        print(f"\n⚠️  AVISO:")
        print(f"  Este é um dataset SINTÉTICO para testes.")
        print(f"  Para produção, use dados reais de tosse.")
        
        print("="*70)


def criar_dataset_pequeno():
    """Cria um dataset pequeno para testes rápidos"""
    criador = CriadorDatasetExemplo(num_amostras_por_classe=10)
    criador.criar()
    print("\n🔬 Dataset PEQUENO criado para testes rápidos!")


def criar_dataset_medio():
    """Cria um dataset médio para desenvolvimento"""
    criador = CriadorDatasetExemplo(num_amostras_por_classe=50)
    criador.criar()
    print("\n⚡ Dataset MÉDIO criado para desenvolvimento!")


def criar_dataset_grande():
    """Cria um dataset grande para testes mais realistas"""
    criador = CriadorDatasetExemplo(num_amostras_por_classe=100)
    criador.criar()
    print("\n🏋️ Dataset GRANDE criado para testes realistas!")


def menu_principal():
    """Menu interativo para criar dataset"""
    print("="*70)
    print("CRIADOR DE DATASET DE EXEMPLO - ANÁLISE DE TOSSE")
    print("="*70)
    
    print("\nEscolha o tamanho do dataset:")
    print("  1. PEQUENO (10 amostras/classe) - Testes rápidos")
    print("  2. MÉDIO (50 amostras/classe) - Desenvolvimento")
    print("  3. GRANDE (100 amostras/classe) - Testes realistas")
    print("  4. PERSONALIZADO - Escolha o número")
    print("  5. Sair")
    
    while True:
        opcao = input("\nOpção (1-5): ").strip()
        
        if opcao == '1':
            criar_dataset_pequeno()
            break
        elif opcao == '2':
            criar_dataset_medio()
            break
        elif opcao == '3':
            criar_dataset_grande()
            break
        elif opcao == '4':
            try:
                num = int(input("Número de amostras por classe: "))
                if num > 0:
                    criador = CriadorDatasetExemplo(num_amostras_por_classe=num)
                    criador.criar()
                    print(f"\n🎯 Dataset PERSONALIZADO criado com {num} amostras por classe!")
                else:
                    print("❌ Número deve ser maior que 0!")
            except ValueError:
                print("❌ Entrada inválida! Digite um número.")
            break
        elif opcao == '5':
            print("\n👋 Saindo...")
            break
        else:
            print("❌ Opção inválida! Tente novamente.")


if __name__ == "__main__":
    menu_principal()