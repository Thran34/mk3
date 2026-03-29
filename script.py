import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('war5.csv', sep=';', decimal=',')

    print("Podgląd wczytanych danych:")
    print(df.head())
    
    x1 = df['x1'].values
    x2 = df['x2'].values
    y = df['y'].values

    A = np.column_stack((x1, x2))
    b = y

    U, S, VT = np.linalg.svd(A, full_matrices=False)

    S_inv = np.diag(1 / S) 
    
    wspolczynniki = VT.T @ S_inv @ U.T @ b

    a = wspolczynniki[0]
    b_wsp = wspolczynniki[1]

    print("\n--- WYNIKI ---")
    print(f"Obliczone współczynniki:")
    print(f"a = {a:.4f}")
    print(f"b = {b_wsp:.4f}")

    wspolczynniki_alt = np.linalg.pinv(A) @ b
    print(f"Współczynniki z np.linalg.pinv: a = {wspolczynniki_alt[0]:.4f}, b = {wspolczynniki_alt[1]:.4f}")

    y_pred = A @ wspolczynniki

    plt.figure(figsize=(10, 6))
    plt.plot(y, 'ko', label='Dane rzeczywiste (y)')
    plt.plot(y_pred, 'r-', linewidth=2, label='Regresja (y obliczone)')
    
    plt.title('Regresja wieloliniowa z użyciem macierzy pseudoodwrotnej')
    plt.xlabel('Indeks próbki')
    plt.ylabel('Wartość')
    plt.legend()
    plt.grid(True)
    plt.show()

except FileNotFoundError:
    print("Brak pliku war5.csv.")