# test_model.py

import pytest
import tensorflow as tf
import numpy as np

# --- Konfigurasi Awal ---
# Sesuaikan path ini jika model Anda berada di direktori lain
MODEL_PATH = 'model.h5' 
# Ukuran gambar yang diharapkan oleh model (sesuai saat training)
IMAGE_SIZE = (150, 150)
# Jumlah kelas/kategori sampah (cardboard, glass, metal, paper, plastic, trash)
NUM_CLASSES = 6

# --- Fixture untuk Memuat Model ---
# Pytest fixture ini akan memuat model sekali saja per sesi tes,
# sehingga lebih efisien daripada memuatnya di setiap fungsi tes.
@pytest.fixture(scope="session")
def loaded_model():
    """Memuat model Keras dari file .h5 dan mengembalikannya."""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except (IOError, ImportError) as e:
        pytest.fail(f"Gagal memuat model dari {MODEL_PATH}. Pastikan file ada dan Git LFS terinstall. Error: {e}")

# --- Fungsi Tes ---
def test_model_loading(loaded_model):
    """Tes 1: Memastikan model berhasil dimuat dan bukan None."""
    print(f"Model loaded: {type(loaded_model)}")
    assert loaded_model is not None, "Model seharusnya tidak None setelah dimuat."

def test_model_prediction_output_shape(loaded_model):
    """
    Tes 2: Memastikan bentuk output (output shape) dari prediksi model sudah benar.
    Tes ini membuat gambar dummy acak sebagai input.
    """
    # Membuat gambar dummy dengan noise acak (batch size = 1)
    # Shape: (1, 150, 150, 3) -> 1 gambar, ukuran 150x150, 3 channel warna (RGB)
    dummy_image_batch = np.random.rand(1, *IMAGE_SIZE, 3)

    # Melakukan prediksi
    prediction = loaded_model.predict(dummy_image_batch)

    # Mendapatkan bentuk dari hasil prediksi
    prediction_shape = prediction.shape

    # Bentuk yang diharapkan adalah (batch_size, num_classes) -> (1, 6)
    expected_shape = (1, NUM_CLASSES)
    
    print(f"Prediction output shape: {prediction_shape}")
    print(f"Expected output shape: {expected_shape}")

    assert prediction_shape == expected_shape, \
        f"Bentuk output prediksi salah. Diharapkan {expected_shape}, tapi mendapatkan {prediction_shape}."

def test_model_prediction_values(loaded_model):
    """
    Tes 3: Memastikan nilai output prediksi adalah probabilitas yang valid.
    - Semua nilai harus antara 0 dan 1.
    - Jumlah semua nilai harus mendekati 1.
    """
    # Membuat gambar dummy lain
    dummy_image_batch = np.random.rand(1, *IMAGE_SIZE, 3)
    
    # Melakukan prediksi
    prediction = loaded_model.predict(dummy_image_batch)[0] # Ambil hasil prediksi pertama dari batch

    # Cek apakah semua nilai probabilitas berada di antara 0 dan 1
    all_values_are_probabilities = np.all((prediction >= 0) & (prediction <= 1))
    
    print(f"Prediction values: {prediction}")
    assert all_values_are_probabilities, "Tidak semua nilai output prediksi berada di antara 0 dan 1."

    # Cek apakah jumlah total probabilitas mendekati 1
    # np.isclose digunakan untuk menangani ketidakpresisian floating point
    sum_of_predictions = np.sum(prediction)
    print(f"Sum of predictions: {sum_of_predictions}")
    assert np.isclose(sum_of_predictions, 1.0), \
        f"Jumlah total probabilitas seharusnya mendekati 1, tapi hasilnya {sum_of_predictions}."
