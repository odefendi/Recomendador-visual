import tensorflow as tf
from keras.applications import ResNet50
from keras.models import Model
from keras.layers import Dense, GlobalAveragePooling2D, Input, RandomFlip, RandomRotation, RandomZoom, Rescaling 
from keras.optimizers import Adam
import matplotlib.pyplot as plt

#Configurações Iniciais
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32
DATA_DIR = 'datasets'
NUM_CLASSES = 4
EPOCHS = 20 

#Preparação dos Dados 
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2, #80% teste, 20% validação
    subset="training",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

# Otimização de performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

#Construindo o Modelo
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(IMG_WIDTH, IMG_HEIGHT, 3))

# Congelar todas as camadas
base_model.trainable = False

# Criamos o modelo completo
inputs = Input(shape=(IMG_WIDTH, IMG_HEIGHT, 3))

# Data Augmentation e Rescaling como camadas do modelo
x = Rescaling(1./255)(inputs)
x = RandomFlip("horizontal")(x)
x = RandomRotation(0.2)(x)
x = RandomZoom(0.2)(x)

# Passamos os dados pelo modelo base congelado
x = base_model(x, training=False)

# Adicionamos nosso classificador no topo
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=inputs, outputs=predictions)

# Compilando o modelo
model.compile(optimizer=Adam(learning_rate=0.0001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("Iniciando o treinamento...")
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds
)

#Salvando o Modelo
model.save('modelo_recomendador_visual.h5')
print("Modelo salvo como 'modelo_recomendador_visual.h5'")

#Plot inicial de metricas do modelo
plt.plot(history.history['accuracy'], label='Acurácia de Treinamento')
plt.plot(history.history['val_accuracy'], label='Acurácia de Validação')
plt.title('Acurácia do Modelo')
plt.ylabel('Acurácia')
plt.xlabel('Época')
plt.legend()
plt.show()