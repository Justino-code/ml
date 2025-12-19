"""
Módulo para fazer predições com modelo treinado de classificação de tosse
"""

import torch
import torch.nn.functional as F
import numpy as np
import librosa
import yaml
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class PreditorTosse:
    """Classe para fazer predições com modelo de classificação de tosse"""
    
    def __init__(self, caminho_modelo=None, caminho_config='configuracoes/config.yaml'):
        """Inicializa o preditor"""
        # Carregar configuração
        with open(caminho_config, 'r', encoding='utf-8') as arquivo:
            self.config = yaml.safe_load(arquivo)
        
        # Configurar dispositivo
        self.dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Carregar modelo
        self.modelo = self._carregar_modelo(caminho_modelo)
        
        # Inicializar processador de áudio
        from ..preprocessamento.processador_audio import ProcessadorAudio
        self.processador = ProcessadorAudio(
            taxa_amostragem=self.config['dados']['taxa_amostragem']
        )
        
        # Nomes das classes
        self.classes = self.config['modelo']['classes']
        
        print(f"Preditor inicializado com sucesso!")
        print(f"Dispositivo: {self.dispositivo}")
        print(f"Classes: {self.classes}")
    
    def _carregar_modelo(self, caminho_modelo):
        """Carrega o modelo treinado"""
        if caminho_modelo is None:
            caminho_modelo = self.config['caminhos']['modelo_salvo']
        
        # Importar classe do modelo
        from ..modelos.modelo_cnn import CNNClassificadorTosse
        
        # Criar modelo com mesma arquitetura
        modelo = CNNClassificadorTosse(
            altura_entrada=self.config['modelo']['altura_espectrograma'],
            largura_entrada=self.config['modelo']['largura_espectrograma'],
            num_classes=len(self.config['modelo']['classes'])
        )
        
        # Carregar pesos treinados
        if Path(caminho_modelo).exists():
            checkpoint = torch.load(caminho_modelo, map_location=self.dispositivo)
            modelo.load_state_dict(checkpoint['estado_modelo'])
            modelo.to(self.dispositivo)
            modelo.eval()  # Modo avaliação
            print(f"Modelo carregado de: {caminho_modelo}")
        else:
            print(f"Aviso: Modelo não encontrado em {caminho_modelo}")
            print("Usando modelo com pesos aleatórios para teste")
        
        return modelo
    
    def preprocessar_audio(self, audio_array):
        """Preprocessa um array de áudio"""
        # Normalizar
        audio = audio_array / np.max(np.abs(audio_array))
        
        # Remover ruído
        audio = self.processador.remover_ruido(audio)
        
        # Extrair espectrograma
        espectrograma = self.processador.extrair_espectrograma_mel(
            audio,
            n_mels=self.config['preprocessamento']['n_mels']
        )
        
        # Redimensionar para tamanho esperado pelo modelo
        from torchvision.transforms import functional as F_torch
        import torchvision.transforms as transforms
        
        # Converter para tensor
        espectrograma_tensor = torch.from_numpy(espectrograma).float()
        
        # Adicionar dimensão de canal e lote
        espectrograma_tensor = espectrograma_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        
        # Redimensionar
        altura = self.config['modelo']['altura_espectrograma']
        largura = self.config['modelo']['largura_espectrograma']
        
        resize_transform = transforms.Resize((altura, largura))
        espectrograma_tensor = resize_transform(espectrograma_tensor)
        
        return espectrograma_tensor
    
    def prever_arquivo_audio(self, caminho_arquivo):
        """Faz predição para um arquivo de áudio"""
        print(f"\nProcessando arquivo: {caminho_arquivo}")
        
        # Carregar áudio
        try:
            audio, _ = librosa.load(
                caminho_arquivo,
                sr=self.config['dados']['taxa_amostragem'],
                mono=True,
                duration=self.config['dados'].get('duracao_audio', 3.0)
            )
        except Exception as e:
            print(f"Erro ao carregar áudio: {e}")
            return None
        
        # Preprocessar
        espectrograma = self.preprocessar_audio(audio)
        
        # Mover para dispositivo correto
        espectrograma = espectrograma.to(self.dispositivo)
        
        # Fazer predição
        with torch.no_grad():
            saidas = self.modelo(espectrograma)
            probabilidades = F.softmax(saidas, dim=1)
            
            # Obter classe predita
            probabilidade_max, classe_predita = torch.max(probabilidades, 1)
            
            # Converter para numpy
            probabilidades_np = probabilidades.cpu().numpy()[0]
            classe_predita = classe_predita.item()
            probabilidade_max = probabilidade_max.item()
        
        # Preparar resultado
        resultado = {
            'classe_predita': self.classes[classe_predita],
            'indice_classe': classe_predita,
            'confianca': probabilidade_max,
            'probabilidades': {
                classe: float(prob) 
                for classe, prob in zip(self.classes, probabilidades_np)
            },
            'recomendacao': self._gerar_recomendacao(
                self.classes[classe_predita], 
                probabilidade_max
            ),
            'arquivo': caminho_arquivo
        }
        
        return resultado
    
    def prever_array_audio(self, audio_array, taxa_amostragem=None):
        """Faz predição para um array de áudio"""
        if taxa_amostragem is None:
            taxa_amostragem = self.config['dados']['taxa_amostragem']
        
        # Redimensionar se necessário
        if len(audio_array.shape) > 1:
            audio_array = np.mean(audio_array, axis=0)  # Converter para mono
        
        # Preprocessar
        espectrograma = self.preprocessar_audio(audio_array)
        
        # Mover para dispositivo correto
        espectrograma = espectrograma.to(self.dispositivo)
        
        # Fazer predição
        with torch.no_grad():
            saidas = self.modelo(espectrograma)
            probabilidades = F.softmax(saidas, dim=1)
            
            # Obter classe predita
            probabilidade_max, classe_predita = torch.max(probabilidades, 1)
            
            # Converter para numpy
            probabilidades_np = probabilidades.cpu().numpy()[0]
            classe_predita = classe_predita.item()
            probabilidade_max = probabilidade_max.item()
        
        # Preparar resultado
        resultado = {
            'classe_predita': self.classes[classe_predita],
            'indice_classe': classe_predita,
            'confianca': probabilidade_max,
            'probabilidades': {
                classe: float(prob) 
                for classe, prob in zip(self.classes, probabilidades_np)
            },
            'recomendacao': self._gerar_recomendacao(
                self.classes[classe_predita], 
                probabilidade_max
            )
        }
        
        return resultado
    
    def _gerar_recomendacao(self, classe_predita, confianca):
        """Gera recomendação baseada na predição"""
        recomendacoes = {
            'normal': [
                "Tosse parece saudável.",
                "Continue monitorando se sintomas persistirem.",
                "Mantenha boa hidratação."
            ],
            'bronquite': [
                "Possível indicação de bronquite.",
                "Recomenda-se consulta médica para avaliação.",
                "Evite irritantes respiratórios como fumaça.",
                "Descanse e mantenha-se hidratado."
            ],
            'pneumonia': [
                "Possível indicação de pneumonia.",
                "CONSULTE UM MÉDICO IMEDIATAMENTE.",
                "Pneumonia pode ser grave se não tratada.",
                "Descanse e evite esforço físico."
            ]
        }
        
        aviso = "⚠️ AVISO: Este é um sistema de auxílio diagnóstico. NÃO substitui avaliação médica profissional."
        
        if confianca < 0.7:
            aviso += "\n⚠️ Confiança baixa na predição. Consulte um médico."
        
        recomendacao_base = recomendacoes.get(classe_predita, ["Consulte um médico para avaliação."])
        
        return {
            'mensagem': recomendacao_base[0],
            'acoes': recomendacao_base[1:],
            'aviso': aviso,
            'urgencia': 'alta' if classe_predita == 'pneumonia' else 
                       'media' if classe_predita == 'bronquite' else 'baixa'
        }
    
    def exibir_resultado(self, resultado):
        """Exibe resultado de forma formatada"""
        if resultado is None:
            print("Nenhum resultado disponível")
            return
        
        print("\n" + "="*60)
        print("RESULTADO DA ANÁLISE DE TOSSE")
        print("="*60)
        
        print(f"\n📊 DIAGNÓSTICO PREDITO: {resultado['classe_predita'].upper()}")
        print(f"🔍 CONFIANÇA: {resultado['confianca']:.2%}")
        
        print(f"\n📈 PROBABILIDADES:")
        for classe, prob in resultado['probabilidades'].items():
            barra = "█" * int(prob * 40)
            print(f"  {classe:12s}: {prob:6.2%} {barra}")
        
        print(f"\n💡 RECOMENDAÇÃO:")
        print(f"  {resultado['recomendacao']['mensagem']}")
        
        for acao in resultado['recomendacao']['acoes']:
            print(f"  • {acao}")
        
        print(f"\n⚠️  {resultado['recomendacao']['aviso']}")
        
        print(f"\n📁 Arquivo analisado: {resultado.get('arquivo', 'Array de áudio')}")
        print("="*60)
    
    def testar_com_audio_exemplo(self, duracao=3.0):
        """Testa o preditor com gravação de áudio em tempo real"""
        try:
            import sounddevice as sd
            import soundfile as sf
            import tempfile
            
            print("\n🎤 TESTE DE GRAVAÇÃO EM TEMPO REAL")
            print("="*40)
            print(f"Gravar {duracao} segundos de áudio...")
            print("Prepare-se para tossir quando solicitado.")
            
            input("Pressione ENTER para começar a gravar...")
            
            # Gravar áudio
            taxa_amostragem = self.config['dados']['taxa_amostragem']
            print(f"\n🎙️  Gravando... (Tosse agora)")
            audio = sd.rec(
                int(duracao * taxa_amostragem),
                samplerate=taxa_amostragem,
                channels=1,
                dtype='float32'
            )
            sd.wait()
            print("✅ Gravação concluída!")
            
            # Salvar em arquivo temporário
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                sf.write(tmp.name, audio, taxa_amostragem)
                caminho_temp = tmp.name
            
            # Analisar
            resultado = self.prever_arquivo_audio(caminho_temp)
            
            # Exibir resultado
            self.exibir_resultado(resultado)
            
            # Limpar arquivo temporário
            import os
            os.unlink(caminho_temp)
            
            return resultado
            
        except ImportError:
            print("Biblioteca sounddevice não instalada. Instale com: pip install sounddevice soundfile")
            return None
        except Exception as e:
            print(f"Erro durante gravação: {e}")
            return None


def exemplo_uso():
    """Exemplo de uso do preditor"""
    print("Exemplo de uso do Preditor de Tosse")
    print("="*50)
    
    # Inicializar preditor
    preditor = PreditorTosse()
    
    # Testar com gravação em tempo real
    print("\n1. Teste com gravação em tempo real:")
    resultado = preditor.testar_com_audio_exemplo(duracao=3.0)
    
    if resultado is None:
        print("\n2. Teste com arquivo de exemplo:")
        # Criar arquivo de exemplo simulado
        import numpy as np
        
        # Gerar áudio de exemplo (ruído branco com padrão de tosse simulado)
        taxa_amostragem = 16000
        duracao = 3.0
        t = np.linspace(0, duracao, int(taxa_amostragem * duracao))
        
        # Simular padrão de tosse (série de pulsos)
        audio_exemplo = np.random.randn(len(t)) * 0.1
        for i in range(3):  # 3 tosses
            inicio = int(0.5 * i * taxa_amostragem)
            fim = inicio + int(0.2 * taxa_amostragem)
            audio_exemplo[inicio:fim] += np.sin(2 * np.pi * 500 * t[inicio:fim]) * 0.5
        
        # Normalizar
        audio_exemplo = audio_exemplo / np.max(np.abs(audio_exemplo))
        
        # Salvar arquivo temporário
        import tempfile
        import soundfile as sf
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            sf.write(tmp.name, audio_exemplo, taxa_amostragem)
            
            # Analisar
            resultado = preditor.prever_arquivo_audio(tmp.name)
            preditor.exibir_resultado(resultado)
        
        import os
        os.unlink(tmp.name)


if __name__ == "__main__":
    exemplo_uso()