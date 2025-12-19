"""
Modelo CNN para classificação de sons de tosse
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNClassificadorTosse(nn.Module):
    """CNN para classificação de sons de tosse"""
    
    def __init__(self, altura_entrada=128, largura_entrada=128, num_classes=3):
        super(CNNClassificadorTosse, self).__init__()
        
        # Primeira camada convolucional
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(32)
        
        # Segunda camada convolucional
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(64)
        
        # Terceira camada convolucional
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(128)
        
        # Camadas totalmente conectadas
        # Calcular o tamanho após as convoluções e pooling
        tamanho_apos_conv = self._calcular_tamanho_apos_conv(altura_entrada, largura_entrada)
        
        self.fc1 = nn.Linear(128 * tamanho_apos_conv[0] * tamanho_apos_conv[1], 256)
        self.dropout1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, num_classes)
        
        # Funções de ativação e pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
    
    def _calcular_tamanho_apos_conv(self, altura, largura):
        """Calcula o tamanho após convoluções e pooling"""
        # Aplicar pooling 3 vezes (cada conv é seguida por pooling)
        for _ in range(3):
            altura = altura // 2
            largura = largura // 2
        return (altura, largura)
    
    def forward(self, x):
        """Propagação para frente"""
        # Primeiro bloco convolucional
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Segundo bloco convolucional
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Terceiro bloco convolucional
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Achatar para camadas totalmente conectadas
        x = x.view(x.size(0), -1)
        
        # Camadas totalmente conectadas
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x
    
    def prever(self, espectrograma):
        """Faz predição para um espectrograma"""
        self.eval()
        with torch.no_grad():
            # Adicionar dimensão do lote e canal
            if len(espectrograma.shape) == 2:
                espectrograma = espectrograma.unsqueeze(0).unsqueeze(0)
            
            # Fazer predição
            saidas = self.forward(espectrograma)
            probabilidades = F.softmax(saidas, dim=1)
            predicao = torch.argmax(probabilidades, dim=1)
            
        return predicao.item(), probabilidades.squeeze().tolist()


class CNNLeveMobile(nn.Module):
    """Versão leve da CNN para dispositivos móveis"""
    
    def __init__(self, num_classes=3):
        super(CNNLeveMobile, self).__init__()
        
        # Arquitetura mais leve
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


if __name__ == "__main__":
    # Testar modelo
    modelo = CNNClassificadorTosse()
    print("Arquitetura do modelo:")
    print(modelo)
    
    # Criar tensor de exemplo
    entrada_exemplo = torch.randn(1, 1, 128, 128)
    saida = modelo(entrada_exemplo)
    
    print(f"\nForma da entrada: {entrada_exemplo.shape}")
    print(f"Forma da saída: {saida.shape}")
    
    # Testar modelo leve
    modelo_leve = CNNLeveMobile()
    saida_leve = modelo_leve(entrada_exemplo)
    print(f"\nForma da saída (leve): {saida_leve.shape}")