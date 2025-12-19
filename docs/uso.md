# 📋 INSTRUÇÕES DE USO - Sistema de Análise de Tosse

## 🚀 COMEÇAR RÁPIDO (5 minutos)

### 1. INSTALAÇÃO

```bash
# 1. Baixe ou copie os arquivos para uma pasta
mkdir analise_tosse
cd analise_tosse

# 2. Instale as dependências básicas
pip install torch torchaudio librosa numpy pandas matplotlib scikit-learn

# 3. Execute para testar
python main.py --sistema
```

### 2. PRIMEIRO TESTE (sem dados)

```bash
# Teste o sistema com dados de exemplo
python scripts/criar_dataset_exemplo.py
# Escolha opção 1 (PEQUENO - 10 arquivos por classe)

# Treine o modelo
python main.py --treinar

# Teste uma predição
python main.py --prever --gravar
```

## 📁 ESTRUTURA DO PROJETO

```
analise_tosse/
├── main.py                    # Programa principal
├── treinar_modelo.py          # Para treinar modelos
├── configuracoes/config.yaml  # Configurações
├── dados/                     # Seus dados de áudio
│   ├── brutos/               # Coloque áudios aqui
│   │   ├── bronquite/        # Tosses com bronquite (.wav)
│   │   ├── pneumonia/        # Tosses com pneumonia (.wav)
│   │   └── normal/           # Tosses normais (.wav)
│   └── rotulos.csv           # Criado automaticamente
├── modelos_treinados/         # Modelos salvos
└── resultados/               # Gráficos e resultados
```

## 📝 PASSO A PASSO COMPLETO

### PASSO 1: Preparar Ambiente

```bash
# 1. Crie um ambiente virtual (opcional)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 2. Instale tudo
pip install torch torchaudio librosa numpy pandas matplotlib scikit-learn soundfile sounddevice
```

### PASSO 2: Organizar Seus Dados

```bash
# 1. Crie a estrutura de pastas
python scripts/preparar_dados.py
# Escolha opção 1

# 2. Coloque seus arquivos .wav nas pastas:
#    dados/brutos/bronquite/
#    dados/brutos/pneumonia/
#    dados/brutos/normal/

# 3. Gere o arquivo de rótulos
python scripts/preparar_dados.py
# Escolha opção 6
```

**Formato dos áudios:**
- Extensão: `.wav` (funciona também .mp3, .flac)
- Recomendado: 16kHz, mono, 16-bit
- Duração: 2-5 segundos
- Nome: qualquer nome

### PASSO 3: Verificar Seus Dados

```bash
# Veja quantos arquivos tem
python scripts/preparar_dados.py
# Escolha opção 2

# Ou use
python main.py --explorar-dados
```

### PASSO 4: Treinar o Modelo

```bash
# Treine com seus dados
python main.py --treinar

# Se não tiver dados, crie exemplos:
python scripts/criar_dataset_exemplo.py
# Escolha opção 2 (50 arquivos por classe)
# Depois: python main.py --treinar
```

**Durante o treinamento você verá:**
- Perda diminuindo
- Acurácia aumentando
- Modelo sendo salvo automaticamente

### PASSO 5: Usar para Análise

```bash
# Opção 1: Analisar arquivo específico
python main.py --prever --arquivo "sua_tosse.wav"

# Opção 2: Gravar e analisar
python main.py --prever --gravar
# Grave 3 segundos de áudio quando solicitado

# Opção 3: Modo interativo
python main.py --prever
# Escolha no menu
```

### PASSO 6: Avaliar Resultados

```bash
# Veja gráficos do treinamento
# Eles são salvos em resultados/

# Avalie o modelo
python main.py --avaliar

# Veja informações do sistema
python main.py --sistema
```

## 🎯 EXEMPLOS PRÁTICOS

### Exemplo 1: Pipeline Completo

```bash
# 1. Coloque 30 arquivos .wav em cada pasta:
#    dados/brutos/bronquite/ (30 arquivos)
#    dados/brutos/pneumonia/ (30 arquivos)
#    dados/brutos/normal/ (30 arquivos)

# 2. Atualize rótulos
python scripts/preparar_dados.py
6

# 3. Treine
python main.py --treinar

# 4. Teste
python main.py --prever --gravar
```

### Exemplo 2: Teste Rápido

```bash
# 1. Crie dados de exemplo
python scripts/criar_dataset_exemplo.py
1

# 2. Treine rápido
python main.py --treinar

# 3. Teste com exemplo
python main.py --prever --arquivo "dados/brutos/bronquite/tosse_bronquite_0000.wav"
```

## ⚙️ CONFIGURAÇÃO (config.yaml)

Principais ajustes:

```yaml
# Em configuracoes/config.yaml

treinamento:
  epocas: 50           # Número de rodadas de treinamento
  tamanho_lote: 32     # Reduza se tiver pouca memória (8 ou 16)
  taxa_aprendizagem: 0.001

modelo:
  classes: ["bronquite", "pneumonia", "normal"]  # Não mude

preprocessamento:
  taxa_amostragem: 16000  # Mantenha 16000
  duracao_alvo: 3.0       # Segundos
```

## 🐛 SOLUÇÃO DE PROBLEMAS

### Problema: "ModuleNotFoundError"
```bash
# Instale a biblioteca faltante
pip install [nome-da-biblioteca]

# Ou instale tudo
pip install torch torchaudio librosa numpy pandas matplotlib scikit-learn soundfile sounddevice tqdm pyyaml
```

### Problema: Pouca memória
```yaml
# Em config.yaml, mude:
treinamento:
  tamanho_lote: 8  # Reduza para 8 ou 16
```

### Problema: Áudio não é reconhecido
```bash
# Converta para WAV 16kHz
# Use o Audacity ou FFmpeg:
# ffmpeg -i audio.mp3 -ar 16000 -ac 1 audio.wav
```

### Problema: Nenhum dado encontrado
```bash
# Crie dados de exemplo primeiro
python scripts/criar_dataset_exemplo.py
1
```

## 📊 O QUE O SISTEMA FAZ

1. **Lê arquivos de áudio** das pastas organizadas
2. **Processa os áudios** extraindo características
3. **Treina uma rede neural** para reconhecer padrões
4. **Classifica novas tosses** em:
   - Bronquite
   - Pneumonia
   - Normal
5. **Fornece recomendações** baseadas no resultado

## ⚠️ AVISO IMPORTANTE

**ESTE SISTEMA É UM AUXÍLIO DIAGNÓSTICO**

❌ NÃO substitui avaliação médica
❌ NÃO fornece diagnóstico definitivo
✅ Auxilia na triagem inicial
✅ Pode ajudar no monitoramento

**SEMPRE consulte um médico para diagnóstico adequado.**

## 📞 COMANDOS RÁPIDOS

```bash
# Ajuda completa
python main.py --ajuda

# Treinar modelo
python main.py --treinar

# Analisar áudio
python main.py --prever --gravar

# Ver dados
python main.py --explorar-dados

# Informações do sistema
python main.py --sistema

# Criar dados de exemplo
python scripts/criar_dataset_exemplo.py
```

## 🎯 RESUMO DOS ARQUIVOS PRINCIPAIS

| Arquivo | O que faz |
|---------|-----------|
| `main.py` | Programa principal com todos os comandos |
| `treinar_modelo.py` | Treina o modelo de machine learning |
| `scripts/preparar_dados.py` | Organiza seus arquivos de áudio |
| `scripts/criar_dataset_exemplo.py` | Cria dados falsos para teste |
| `configuracoes/config.yaml` | Configurações do sistema |

## 🔄 FLUXO DE TRABALHO RECOMENDADO

1. **Teste inicial**: Crie dados de exemplo e treine
2. **Coleta de dados**: Grave tosses reais (com permissão)
3. **Organização**: Coloque áudios nas pastas certas
4. **Treinamento**: Treine o modelo com seus dados
5. **Teste**: Use o modelo para analisar novas tosses
6. **Refinamento**: Adicione mais dados e treine novamente

## 🚨 EM CASO DE DÚVIDAS

1. **Verifique se os áudios estão nas pastas certas**
2. **Execute `python main.py --sistema` para ver erros**
3. **Use dados de exemplo primeiro para testar**
4. **Reduza o tamanho do lote se tiver pouca memória**

---

**Pronto para começar? Execute:**

```bash
python scripts/criar_dataset_exemplo.py
python main.py --treinar
python main.py --prever --gravar
```