import os
import tensorflow as tf
import numpy as np
from numpy.linalg import norm
from PIL import Image
from pygoogle_image import image as py_image
import shutil
import glob
from pathlib import Path

# Configurações Iniciais
MODELO_PATH = 'modelo_recomendador_visual.h5'
IMG_WIDTH, IMG_HEIGHT = 224, 224
PASTA_IMAGENS_RECOMENDADAS = 'recomendacoes_salvas' 

#Carregando o Modelo
print("Carregando modelo...")
model = tf.keras.models.load_model(MODELO_PATH)

feature_extractor = tf.keras.Model(
    inputs=model.inputs,
    outputs=model.get_layer("global_average_pooling2d").output,
)
print("Modelo carregado.")


#Funções Auxiliares
def preprocessar_imagem(img):
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
    return img_array

def extrair_features(img_array):
    features = feature_extractor.predict(img_array)
    return features[0] / norm(features[0])

def buscar_imagens_online(query, num_resultados=20):
    print(f"Baixando imagens de referência para '{query}'...")
    
    if os.path.exists('images'): #Limpa as imagens antigas
        shutil.rmtree('images')
    try:
        py_image.download(keywords=query, limit=num_resultados)
        caminhos_encontrados = glob.glob('images/**/*', recursive=True)
        arquivos_baixados = [f for f in caminhos_encontrados if os.path.isfile(f)]
        
        return arquivos_baixados
        
    except Exception as e:
        print(f"Ocorreu um erro durante a busca de imagens: {e}")
        return []

def calcular_similaridade(vec1, vec2):
    return np.dot(vec1, vec2)

# Função principal da recomendação

def recomendar_por_imagem_referencia(caminho_imagem_ref, top_n=5):    
    print(f"\nGERANDO RECOMENDAÇÕES PARA AS IMAGENS DE REFERÊNCIA")
    print(f"Referência: {caminho_imagem_ref}")

    categoria_ref = Path(caminho_imagem_ref).parts[1]
    img_ref = Image.open(caminho_imagem_ref).convert("RGB")
    img_array_ref = preprocessar_imagem(img_ref)
    features_ref = extrair_features(img_array_ref)
    query_busca_online = f"{categoria_ref} a venda" #Query para busca online
    caminhos_candidatos = buscar_imagens_online(query_busca_online, num_resultados=30)
    
    if not caminhos_candidatos:
        print(f"Nenhuma imagem foi encontrada ou baixada para '{query_busca_online}'.")
        return

    recomendacoes = []
    print(f"Analisando {len(caminhos_candidatos)} imagens encontradas para '{query_busca_online}'...")
    for local_path in caminhos_candidatos:
        try:
            img_online = Image.open(local_path).convert("RGB")
            
            img_array_online = preprocessar_imagem(img_online)
            features_online = extrair_features(img_array_online)
            
            similaridade = calcular_similaridade(features_ref, features_online)
            recomendacoes.append((similaridade, local_path))

        except Exception as e:
            pass
            
    recomendacoes.sort(key=lambda x: x[0], reverse=True)
    
    print(f"\n--- TOP {top_n} RECOMENDAÇÕES VISUAIS PARA {categoria_ref.upper()} ---")
    pasta_salvar = os.path.join(PASTA_IMAGENS_RECOMENDADAS, categoria_ref)# Cria a pasta para salvar as recomendações
    os.makedirs(pasta_salvar, exist_ok=True)
    for i, (sim, path) in enumerate(recomendacoes[:top_n]):

        print(f"{i+1}. Similaridade: {sim:.4f} - Imagem: {path}")
        nome_arquivo_salvo = f"{categoria_ref}_recomendada_{i+1}_{sim:.4f}.jpg"# Salva a imagem recomendada na pasta
        caminho_salvar = os.path.join(pasta_salvar, nome_arquivo_salvo)
        try:
            shutil.copy(path, caminho_salvar)
            print(f"   Salva como: {caminho_salvar}")
        except Exception as e:
            print(f"   Erro ao salvar imagem {path}: {e}")

#Execução
if __name__ == '__main__':
    imagens_de_exemplo = [
        'datasets/guitarra/train/electric_guitar/0A54ZA7QVG0T.jpg', 
        'datasets/relogios/train/1_6_jpg.rf.60812a683a5902d19f806de344a784c6.jpg', 
        'datasets/bone/train/image--44-_jpg.rf.a50916e0ef29536f58c00b5734309065.jpg', 
        'datasets/tenis/train/0vievpvtr9o21_jpg.rf.ca39e1d7b1b989774b9d87287204e159.jpg', 
        ]
    
    for img_exemplo in imagens_de_exemplo: #Analisando as imagens de exemplo
        if not os.path.exists(img_exemplo):
            print(f"\nERRO: A imagem de exemplo '{img_exemplo}' não foi encontrada.")
            print("Por favor, verifique e atualize os caminhos das imagens em 'imagens_de_exemplo'.")
        else:
            recomendar_por_imagem_referencia(img_exemplo, top_n=5)
    
    if os.path.exists('images'):
        print("\nLimpando imagens temporárias baixadas...") # Limpa as imagens baixadas temporariamente
        shutil.rmtree('images')
        print("Limpeza concluída.")