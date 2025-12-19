"""
Extrator de características OTIMIZADO para CNN
Fornece exatamente o que a CNN precisa: espectrogramas e MFCCs
"""

import numpy as np
import librosa
from typing import Dict, Tuple


class ExtratorCaracteristicasCNN:
    """
    Extrai APENAS as características que a CNN precisa:
    - Espectrograma Mel (para convoluções)
    - MFCCs (opcional, como canal adicional)
    """
    
    def __init__(self, taxa_amostragem: int = 16000):
        self.taxa_amostragem = taxa_amostragem
        
        # Configurações otimizadas para tosse (baseado no artigo)
        self.config = {
            'n_mels': 128,          # Resolução do espectrograma Mel
            'n_mfcc': 40,           # Coeficientes MFCC
            'n_fft': 2048,          # Tamanho da FFT
            'hop_length': 512,      # Hop length (reduz dimensão temporal)
            'fmax': 8000,           # Frequência máxima (tosse é principalmente < 8kHz)
        }
    
    def extrair_para_cnn(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extrai características otimizadas para CNN
        Retorna apenas o que a CNN precisa
        """
        # 1. ESPECTROGRAMA MEL (input principal da CNN)
        espectrograma_mel = self._extrair_espectrograma_mel(audio)
        
        # 2. MFCCs (pode ser usado como canal adicional)
        mfcc = self._extrair_mfcc(audio)
        
        return {
            'espectrograma_mel': espectrograma_mel,  # Shape: (n_mels, tempo)
            'mfcc': mfcc,                            # Shape: (n_mfcc, tempo)
        }
    
    def _extrair_espectrograma_mel(self, audio: np.ndarray) -> np.ndarray:
        """Extrai espectrograma Mel (Log-Mel)"""
        # Espectrograma Mel
        S = librosa.feature.melspectrogram(
            y=audio,
            sr=self.taxa_amostragem,
            n_mels=self.config['n_mels'],
            n_fft=self.config['n_fft'],
            hop_length=self.config['hop_length'],
            fmax=self.config['fmax']
        )
        
        # Converter para dB (log)
        S_db = librosa.power_to_db(S, ref=np.max)
        
        return S_db
    
    def _extrair_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extrai coeficientes MFCC"""
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.taxa_amostragem,
            n_mfcc=self.config['n_mfcc'],
            n_fft=self.config['n_fft'],
            hop_length=self.config['hop_length'],
            fmax=self.config['fmax']
        )
        return mfcc
    
    def preparar_entrada_cnn(self, audio: np.ndarray, usar_mfcc: bool = False) -> np.ndarray:
        """
        Prepara entrada para CNN:
        - Se usar_mfcc=False: retorna espectrograma (1 canal)
        - Se usar_mfcc=True: retorna espectrograma + MFCC (2 canais)
        """
        # Extrair características
        features = self.extrair_para_cnn(audio)
        espectrograma = features['espectrograma_mel']
        
        if not usar_mfcc:
            # Apenas espectrograma (1 canal)
            # Adicionar dimensão do canal: (1, altura, largura)
            entrada = espectrograma[np.newaxis, :, :]
        else:
            # Espectrograma + MFCC (2 canais)
            mfcc = features['mfcc']
            
            # Redimensionar MFCC para mesma altura do espectrograma
            from scipy import interpolate
            mfcc_resized = self._redimensionar_mfcc(mfcc, espectrograma.shape[0])
            
            # Stack: (2, altura, largura)
            entrada = np.stack([espectrograma, mfcc_resized], axis=0)
        
        return entrada
    
    def _redimensionar_mfcc(self, mfcc: np.ndarray, nova_altura: int) -> np.ndarray:
        """Redimensiona MFCC para mesma altura do espectrograma"""
        from scipy import interpolate
        
        altura_original, largura = mfcc.shape
        
        if altura_original == nova_altura:
            return mfcc
        
        # Interpolar para nova altura
        x = np.linspace(0, 1, altura_original)
        x_novo = np.linspace(0, 1, nova_altura)
        
        mfcc_resized = np.zeros((nova_altura, largura))
        
        for i in range(largura):
            interp_func = interpolate.interp1d(x, mfcc[:, i], kind='linear')
            mfcc_resized[:, i] = interp_func(x_novo)
        
        return mfcc_resized
    
    def visualizar_entrada_cnn(self, audio: np.ndarray):
        """Visualiza a entrada que vai para a CNN"""
        import matplotlib.pyplot as plt
        
        features = self.extrair_para_cnn(audio)
        espectrograma = features['espectrograma_mel']
        mfcc = features['mfcc']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # 1. Forma de onda
        axes[0].plot(audio)
        axes[0].set_title('Forma de Onda da Tosse')
        axes[0].set_xlabel('Amostras')
        axes[0].set_ylabel('Amplitude')
        axes[0].grid(True, alpha=0.3)
        
        # 2. Espectrograma Mel (input da CNN)
        img = librosa.display.specshow(
            espectrograma,
            sr=self.taxa_amostragem,
            hop_length=self.config['hop_length'],
            x_axis='time',
            y_axis='mel',
            ax=axes[1]
        )
        axes[1].set_title('Espectrograma Mel (Input CNN)')
        plt.colorbar(img, ax=axes[1], format='%+2.0f dB')
        
        # 3. MFCCs
        img = librosa.display.specshow(
            mfcc,
            sr=self.taxa_amostragem,
            hop_length=self.config['hop_length'],
            x_axis='time',
            ax=axes[2]
        )
        axes[2].set_title('MFCCs (Canal Adicional)')
        plt.colorbar(img, ax=axes[2])
        
        plt.tight_layout()
        plt.show()
        
        # Informações técnicas
        print("📊 INFORMAÇÕES DA ENTRADA CNN:")
        print(f"  Espectrograma shape: {espectrograma.shape}")
        print(f"  MFCC shape: {mfcc.shape}")
        print(f"  Duração do áudio: {len(audio)/self.taxa_amostragem:.2f}s")
        print(f"  Resolução temporal: {espectrograma.shape[1]} frames")
        print(f"  Resolução frequência: {espectrograma.shape[0]} bandas Mel")


# Função simplificada para uso no pipeline
def processar_audio_para_cnn(audio: np.ndarray, taxa_amostragem: int = 16000) -> np.ndarray:
    """
    Função única para processar áudio para CNN
    Retorna entrada pronta para o modelo
    """
    extrator = ExtratorCaracteristicasCNN(taxa_amostragem)
    return extrator.preparar_entrada_cnn(audio, usar_mfcc=False)


if __name__ == "__main__":
    print("🧪 TESTE: Extrator para CNN")
    print("="*50)
    
    # Criar áudio de exemplo (tosse sintética)
    taxa = 16000
    duracao = 3.0
    t = np.linspace(0, duracao, int(taxa * duracao))
    
    # Tosse simples
    audio = np.random.randn(len(t)) * 0.1
    for i in range(3):
        inicio = 0.5 + i * 0.8
        inicio_idx = int(inicio * taxa)
        fim_idx = inicio_idx + int(0.2 * taxa)
        audio[inicio_idx:fim_idx] += np.sin(2 * np.pi * 200 * (t[inicio_idx:fim_idx] - inicio))
    
    audio = audio / np.max(np.abs(audio))
    
    # Testar extrator
    extrator = ExtratorCaracteristicasCNN(taxa)
    
    print("\n1. Extraindo características para CNN...")
    features = extrator.extrair_para_cnn(audio)
    print(f"   Espectrograma shape: {features['espectrograma_mel'].shape}")
    print(f"   MFCC shape: {features['mfcc'].shape}")
    
    print("\n2. Preparando entrada para CNN...")
    entrada_simples = extrator.preparar_entrada_cnn(audio, usar_mfcc=False)
    print(f"   Entrada (1 canal) shape: {entrada_simples.shape}")
    
    entrada_dupla = extrator.preparar_entrada_cnn(audio, usar_mfcc=True)
    print(f"   Entrada (2 canais) shape: {entrada_dupla.shape}")
    
    print("\n3. Visualizando...")
    extrator.visualizar_entrada_cnn(audio)