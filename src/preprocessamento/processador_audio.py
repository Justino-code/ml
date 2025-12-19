"""
Módulo para processamento de áudio de tosse
"""

import librosa
import numpy as np
import soundfile as sf
from scipy import signal
import matplotlib.pyplot as plt
import os


class ProcessadorAudio:
    """Classe para processar arquivos de áudio de tosse"""
    
    def __init__(self, taxa_amostragem=16000):
        self.taxa_amostragem = taxa_amostragem
    
    def carregar_audio(self, caminho_arquivo):
        """Carrega arquivo de áudio"""
        audio, _ = librosa.load(caminho_arquivo, sr=self.taxa_amostragem, mono=True)
        return audio
    
    def normalizar_audio(self, audio):
        """Normaliza o sinal de áudio"""
        return audio / np.max(np.abs(audio))
    
    def remover_ruido(self, audio, ordem=5, corte=4000):
        """Remove ruído com filtro Butterworth"""
        b, a = signal.butter(ordem, corte/(self.taxa_amostragem/2), btype='low')
        audio_filtrado = signal.filtfilt(b, a, audio)
        return audio_filtrado
    
    def extrair_espectrograma_mel(self, audio, n_mels=128):
        """Extrai espectrograma Mel"""
        espectrograma = librosa.feature.melspectrogram(
            y=audio,
            sr=self.taxa_amostragem,
            n_mels=n_mels,
            n_fft=2048,
            hop_length=512
        )
        espectrograma_db = librosa.power_to_db(espectrograma, ref=np.max)
        return espectrograma_db
    
    def extrair_mfcc(self, audio, n_mfcc=40):
        """Extrai coeficientes MFCC"""
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.taxa_amostragem,
            n_mfcc=n_mfcc,
            n_fft=2048,
            hop_length=512
        )
        return mfcc
    
    def preprocessar_arquivo(self, caminho_entrada, caminho_saida=None):
        """Processa um arquivo de áudio completo"""
        # Carregar áudio
        audio = self.carregar_audio(caminho_entrada)
        
        # Normalizar
        audio = self.normalizar_audio(audio)
        
        # Remover ruído
        audio = self.remover_ruido(audio)
        
        # Extrair características
        espectrograma = self.extrair_espectrograma_mel(audio)
        mfcc = self.extrair_mfcc(audio)
        
        # Salvar se caminho for fornecido
        if caminho_saida:
            np.save(caminho_saida, {
                'audio': audio,
                'espectrograma': espectrograma,
                'mfcc': mfcc
            })
        
        return {
            'audio': audio,
            'espectrograma': espectrograma,
            'mfcc': mfcc
        }
    
    def visualizar_audio(self, audio, titulo="Visualização do Áudio"):
        """Visualiza o sinal de áudio"""
        plt.figure(figsize=(12, 4))
        plt.plot(audio)
        plt.title(titulo)
        plt.xlabel("Amostras")
        plt.ylabel("Amplitude")
        plt.show()
    
    def visualizar_espectrograma(self, espectrograma, titulo="Espectrograma Mel"):
        """Visualiza o espectrograma"""
        plt.figure(figsize=(12, 4))
        plt.imshow(espectrograma, aspect='auto', origin='lower')
        plt.title(titulo)
        plt.xlabel("Tempo")
        plt.ylabel("Frequência (Mel)")
        plt.colorbar(format='%+2.0f dB')
        plt.show()


if __name__ == "__main__":
    # Exemplo de uso
    processador = ProcessadorAudio()
    
    # Carregar e processar arquivo de exemplo
    dados_audio = processador.preprocessar_arquivo("exemplo.wav")
    
    # Visualizar resultados
    processador.visualizar_audio(dados_audio['audio'])
    processador.visualizar_espectrograma(dados_audio['espectrograma'])