"""
Teste rápido do dataset de exemplo
Execute este script para verificar se tudo funciona
"""

import subprocess
import sys
import os

def testar_rapido():
    """Teste rápido do dataset"""
    print("🧪 TESTE RÁPIDO DO DATASET DE EXEMPLO")
    print("="*50)
    
    # 1. Criar dataset pequeno
    print("\n1. Criando dataset pequeno...")
    from scripts.criar_dataset_exemplo import criar_dataset_pequeno
    
    try:
        criar_dataset_pequeno()
        print("✅ Dataset criado com sucesso!")
    except Exception as e:
        print(f"❌ Erro ao criar dataset: {e}")
        return False
    
    # 2. Verificar arquivos
    print("\n2. Verificando arquivos criados...")
    
    arquivos_verificar = [
        'dados/rotulos.csv',
        'dados/brutos/bronquite/',
        'dados/brutos/pneumonia/',
        'dados/brutos/normal/',
        'dados/exemplo/testar_dataset.py'
    ]
    
    for arquivo in arquivos_verificar:
        if os.path.exists(arquivo):
            print(f"  ✅ {arquivo}")
        else:
            print(f"  ❌ {arquivo}")
    
    # 3. Executar teste do dataset
    print("\n3. Executando teste do dataset...")
    
    try:
        resultado = subprocess.run(
            [sys.executable, 'dados/exemplo/testar_dataset.py'],
            capture_output=True,
            text=True
        )
        
        if resultado.returncode == 0:
            print("✅ Teste do dataset executado com sucesso!")
            
            # Mostrar saída resumida
            linhas = resultado.stdout.split('\n')
            for linha in linhas[:20]:  # Primeiras 20 linhas
                if linha.strip():
                    print(f"  {linha}")
            
            if len(linhas) > 20:
                print("  ... (saída truncada)")
                
        else:
            print("❌ Erro ao executar teste do dataset:")
            print(resultado.stderr)
            
    except Exception as e:
        print(f"❌ Erro ao executar teste: {e}")
    
    # 4. Testar comando principal
    print("\n4. Testando comando principal...")
    
    comandos = [
        ["python", "main.py", "--explorar-dados"],
        ["python", "main.py", "--sistema"]
    ]
    
    for comando in comandos:
        print(f"\n  Executando: {' '.join(comando)}")
        try:
            resultado = subprocess.run(
                comando,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if resultado.returncode == 0:
                print("  ✅ Comando executado com sucesso!")
            else:
                print(f"  ⚠️  Código de retorno: {resultado.returncode}")
                
        except subprocess.TimeoutExpired:
            print("  ⏱️  Comando expirou (timeout)")
        except Exception as e:
            print(f"  ❌ Erro: {e}")
    
    print("\n" + "="*50)
    print("🎉 TESTE CONCLUÍDO!")
    print("\nPróximos passos:")
    print("  python main.py --treinar")
    print("  python main.py --prever --gravar")
    
    return True

if __name__ == "__main__":
    testar_rapido()