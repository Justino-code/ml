"""
Treinador para o modelo de classificação de tosse
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os
import time
from tqdm import tqdm


class TreinadorModeloTosse:
    """Classe para treinar e avaliar o modelo de tosse"""
    
    def __init__(self, modelo, dispositivo='cuda' if torch.cuda.is_available() else 'cpu'):
        self.modelo = modelo
        self.dispositivo = dispositivo
        self.modelo.to(self.dispositivo)
        
        # Histórico de treinamento
        self.historico = {
            'perda_treino': [],
            'acuracia_treino': [],
            'perda_validacao': [],
            'acuracia_validacao': []
        }
    
    def configurar_otimizador(self, taxa_aprendizagem=0.001):
        """Configura otimizador e função de perda"""
        self.otimizador = optim.Adam(self.modelo.parameters(), lr=taxa_aprendizagem)
        self.criterio = nn.CrossEntropyLoss()
    
    def treinar_epoca(self, carregador_treino):
        """Treina por uma época"""
        self.modelo.train()
        perda_total = 0
        corretos_total = 0
        total_amostras = 0
        
        barra_progresso = tqdm(carregador_treino, desc="Treinamento")
        for dados, rotulos in barra_progresso:
            dados = dados.to(self.dispositivo)
            rotulos = rotulos.to(self.dispositivo)
            
            # Zerar gradientes
            self.otimizador.zero_grad()
            
            # Forward pass
            saidas = self.modelo(dados)
            perda = self.criterio(saidas, rotulos)
            
            # Backward pass
            perda.backward()
            self.otimizador.step()
            
            # Calcular estatísticas
            perda_total += perda.item() * dados.size(0)
            _, predicoes = torch.max(saidas, 1)
            corretos_total += (predicoes == rotulos).sum().item()
            total_amostras += dados.size(0)
            
            # Atualizar barra de progresso
            barra_progresso.set_postfix({
                'Perda': perda_total/total_amostras,
                'Acurácia': corretos_total/total_amostras
            })
        
        perda_media = perda_total / total_amostras
        acuracia = corretos_total / total_amostras
        
        return perda_media, acuracia
    
    def validar(self, carregador_validacao):
        """Valida o modelo"""
        self.modelo.eval()
        perda_total = 0
        corretos_total = 0
        total_amostras = 0
        
        todas_predicoes = []
        todos_rotulos = []
        
        with torch.no_grad():
            for dados, rotulos in carregador_validacao:
                dados = dados.to(self.dispositivo)
                rotulos = rotulos.to(self.dispositivo)
                
                # Forward pass
                saidas = self.modelo(dados)
                perda = self.criterio(saidas, rotulos)
                
                # Calcular estatísticas
                perda_total += perda.item() * dados.size(0)
                _, predicoes = torch.max(saidas, 1)
                corretos_total += (predicoes == rotulos).sum().item()
                total_amostras += dados.size(0)
                
                # Armazenar para métricas
                todas_predicoes.extend(predicoes.cpu().numpy())
                todos_rotulos.extend(rotulos.cpu().numpy())
        
        perda_media = perda_total / total_amostras
        acuracia = corretos_total / total_amostras
        
        return perda_media, acuracia, todas_predicoes, todos_rotulos
    
    def treinar(self, carregador_treino, carregador_validacao, epocas=50):
        """Treina o modelo por várias épocas"""
        print(f"Iniciando treinamento por {epocas} épocas...")
        print(f"Dispositivo: {self.dispositivo}")
        
        melhor_acuracia = 0
        melhor_modelo = None
        
        for epoca in range(epocas):
            print(f"\nÉpoca {epoca+1}/{epocas}")
            
            # Treinar
            inicio_tempo = time.time()
            perda_treino, acuracia_treino = self.treinar_epoca(carregador_treino)
            tempo_treino = time.time() - inicio_tempo
            
            # Validar
            perda_validacao, acuracia_validacao, predicoes, rotulos = self.validar(carregador_validacao)
            
            # Atualizar histórico
            self.historico['perda_treino'].append(perda_treino)
            self.historico['acuracia_treino'].append(acuracia_treino)
            self.historico['perda_validacao'].append(perda_validacao)
            self.historico['acuracia_validacao'].append(acuracia_validacao)
            
            # Salvar melhor modelo
            if acuracia_validacao > melhor_acuracia:
                melhor_acuracia = acuracia_validacao
                melhor_modelo = self.modelo.state_dict().copy()
                print(f"  Nova melhor acurácia: {melhor_acuracia:.4f}")
            
            print(f"  Treino - Perda: {perda_treino:.4f}, Acurácia: {acuracia_treino:.4f}")
            print(f"  Validação - Perda: {perda_validacao:.4f}, Acurácia: {acuracia_validacao:.4f}")
            print(f"  Tempo: {tempo_treino:.2f}s")
        
        # Restaurar melhor modelo
        self.modelo.load_state_dict(melhor_modelo)
        print(f"\nMelhor acurácia na validação: {melhor_acuracia:.4f}")
        
        return self.historico
    
    def avaliar_modelo(self, carregador_teste, classes_nomes):
        """Avalia o modelo no conjunto de teste"""
        print("\n" + "="*50)
        print("AVALIAÇÃO NO CONJUNTO DE TESTE")
        print("="*50)
        
        self.modelo.eval()
        todas_predicoes = []
        todos_rotulos = []
        todas_probabilidades = []
        
        with torch.no_grad():
            for dados, rotulos in carregador_teste:
                dados = dados.to(self.dispositivo)
                rotulos = rotulos.to(self.dispositivo)
                
                saidas = self.modelo(dados)
                probabilidades = torch.softmax(saidas, dim=1)
                _, predicoes = torch.max(saidas, 1)
                
                todas_predicoes.extend(predicoes.cpu().numpy())
                todos_rotulos.extend(rotulos.cpu().numpy())
                todas_probabilidades.extend(probabilidades.cpu().numpy())
        
        # Relatório de classificação
        print("\nRELATÓRIO DE CLASSIFICAÇÃO:")
        print(classification_report(
            todos_rotulos,
            todas_predicoes,
            target_names=classes_nomes,
            digits=4
        ))
        
        # Matriz de confusão
        self.plotar_matriz_confusao(
            todos_rotulos,
            todas_predicoes,
            classes_nomes
        )
        
        # Métricas adicionais
        acuracia = np.mean(np.array(todas_predicoes) == np.array(todos_rotulos))
        print(f"\nAcurácia total: {acuracia:.4f}")
        
        return todas_predicoes, todos_rotulos, todas_probabilidades
    
    def plotar_matriz_confusao(self, rotulos_verdadeiros, rotulos_preditos, classes_nomes):
        """Plota matriz de confusão"""
        matriz = confusion_matrix(rotulos_verdadeiros, rotulos_preditos)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            matriz,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=classes_nomes,
            yticklabels=classes_nomes
        )
        plt.title('Matriz de Confusão')
        plt.ylabel('Rótulo Verdadeiro')
        plt.xlabel('Rótulo Predito')
        plt.tight_layout()
        plt.savefig('resultados/matriz_confusao.png', dpi=300)
        plt.show()
    
    def plotar_historico_treinamento(self):
        """Plota histórico de treinamento"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plotar perda
        ax1.plot(self.historico['perda_treino'], label='Treino')
        ax1.plot(self.historico['perda_validacao'], label='Validação')
        ax1.set_title('Perda durante o Treinamento')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Perda')
        ax1.legend()
        ax1.grid(True)
        
        # Plotar acurácia
        ax2.plot(self.historico['acuracia_treino'], label='Treino')
        ax2.plot(self.historico['acuracia_validacao'], label='Validação')
        ax2.set_title('Acurácia durante o Treinamento')
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Acurácia')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('resultados/historico_treinamento.png', dpi=300)
        plt.show()
    
    def salvar_modelo(self, caminho='modelos_treinados/melhor_modelo.pth'):
        """Salva o modelo treinado"""
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        
        torch.save({
            'estado_modelo': self.modelo.state_dict(),
            'historico': self.historico,
            'configuracao': {
                'nome': self.modelo.__class__.__name__,
                'dispositivo': self.dispositivo
            }
        }, caminho)
        
        print(f"Modelo salvo em: {caminho}")
    
    def carregar_modelo(self, caminho='modelos_treinados/melhor_modelo.pth'):
        """Carrega modelo salvo"""
        if os.path.exists(caminho):
            checkpoint = torch.load(caminho, map_location=self.dispositivo)
            self.modelo.load_state_dict(checkpoint['estado_modelo'])
            self.historico = checkpoint.get('historico', {})
            print(f"Modelo carregado de: {caminho}")
            return True
        else:
            print(f"Arquivo não encontrado: {caminho}")
            return False


if __name__ == "__main__":
    # Exemplo de uso
    from ..modelos.modelo_cnn import CNNClassificadorTosse
    from torch.utils.data import TensorDataset, DataLoader
    
    # Criar dados de exemplo
    dados_treino = torch.randn(100, 1, 128, 128)
    rotulos_treino = torch.randint(0, 3, (100,))
    
    dados_validacao = torch.randn(20, 1, 128, 128)
    rotulos_validacao = torch.randint(0, 3, (20,))
    
    # Criar datasets
    dataset_treino = TensorDataset(dados_treino, rotulos_treino)
    dataset_validacao = TensorDataset(dados_validacao, rotulos_validacao)
    
    # Criar dataloaders
    carregador_treino = DataLoader(dataset_treino, batch_size=8, shuffle=True)
    carregador_validacao = DataLoader(dataset_validacao, batch_size=8, shuffle=False)
    
    # Criar e treinar modelo
    modelo = CNNClassificadorTosse(num_classes=3)
    treinador = TreinadorModeloTosse(modelo)
    treinador.configurar_otimizador(taxa_aprendizagem=0.001)
    
    # Treinar
    historico = treinador.treinar(
        carregador_treino,
        carregador_validacao,
        epocas=5
    )
    
    # Salvar modelo
    treinador.salvar_modelo()