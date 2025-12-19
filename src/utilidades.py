"""
Funções utilitárias para o projeto
"""

import yaml
import torch
import numpy as np
import os
import random


def carregar_configuracao(caminho='configuracoes/config.yaml'):
    """Carrega o arquivo de configuração"""
    with open(caminho, 'r', encoding='utf-8') as arquivo:
        config = yaml.safe_load(arquivo)
    return config


def definir_semente(semente=42):
    """Define semente para reprodutibilidade"""
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(semente)
        torch.cuda.manual_seed_all(semente)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Semente definida como: {semente}")


def verificar_dispositivo():
    """Verifica e retorna o dispositivo disponível"""
    if torch.cuda.is_available():
        dispositivo = torch.device('cuda')
        print(f"Dispositivo: CUDA ({torch.cuda.get_device_name(0)})")
    elif torch.backends.mps.is_available():
        dispositivo = torch.device('mps')
        print("Dispositivo: MPS (Apple Silicon)")
    else:
        dispositivo = torch.device('cpu')
        print("Dispositivo: CPU")
    
    return dispositivo


def criar_diretorios():
    """Cria todos os diretórios necessários"""
    diretorios = [
        'dados/brutos',
        'dados/processados',
        'dados/externos',
        'modelos_treinados',
        'resultados',
        'configuracoes'
    ]
    
    for diretorio in diretorios:
        os.makedirs(diretorio, exist_ok=True)
        print(f"Diretório criado/verificado: {diretorio}")


def converter_para_tflite(modelo_pytorch, caminho_saida):
    """
    Converte modelo PyTorch para TensorFlow Lite
    Nota: Esta função requer tensorflow
    """
    try:
        import tensorflow as tf
        import onnx
        from onnx_tf.backend import prepare
        
        # Primeiro converter para ONNX
        caminho_onnx = caminho_saida.replace('.tflite', '.onnx')
        
        # Entrada dummy para exportar ONNX
        entrada_dummy = torch.randn(1, 1, 128, 128)
        
        # Exportar para ONNX
        torch.onnx.export(
            modelo_pytorch,
            entrada_dummy,
            caminho_onnx,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        
        # Converter ONNX para TensorFlow
        modelo_onnx = onnx.load(caminho_onnx)
        tf_rep = prepare(modelo_onnx)
        
        # Converter para TensorFlow Lite
        conversor = tf.lite.TFLiteConverter.from_saved_model(tf_rep)
        tflite_modelo = conversor.convert()
        
        # Salvar modelo TFLite
        with open(caminho_saida, 'wb') as f:
            f.write(tflite_modelo)
        
        print(f"Modelo TFLite salvo em: {caminho_saida}")
        
        # Limpar arquivo ONNX temporário
        if os.path.exists(caminho_onnx):
            os.remove(caminho_onnx)
            
    except ImportError as e:
        print(f"Erro na conversão TFLite. Instale: pip install tensorflow onnx onnx-tf")
        print(f"Erro detalhado: {e}")


def imprimir_informacoes_sistema():
    """Imprime informações do sistema"""
    import platform
    import psutil
    
    print("\n" + "="*50)
    print("INFORMAÇÕES DO SISTEMA")
    print("="*50)
    
    # Sistema operacional
    print(f"Sistema: {platform.system()} {platform.release()}")
    
    # Python
    print(f"Python: {platform.python_version()}")
    
    # PyTorch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA disponível: {torch.cuda.is_available()}")
    
    # CPU
    print(f"CPU: {platform.processor()}")
    print(f"Núcleos: {psutil.cpu_count(logical=False)}")
    print(f"Threads: {psutil.cpu_count(logical=True)}")
    
    # RAM
    ram = psutil.virtual_memory()
    print(f"RAM Total: {ram.total / (1024**3):.2f} GB")
    print(f"RAM Disponível: {ram.available / (1024**3):.2f} GB")
    
    print("="*50)


if __name__ == "__main__":
    # Testar funções utilitárias
    definir_semente(42)
    dispositivo = verificar_dispositivo()
    criar_diretorios()
    imprimir_informacoes_sistema()
    
    # Carregar configuração se existir
    if os.path.exists('configuracoes/config.yaml'):
        config = carregar_configuracao()
        print(f"\nConfiguração carregada: {len(config)} seções")