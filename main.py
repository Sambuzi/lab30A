import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#differenziazione di ordine n con intervallo m dei dati per rendere stazionaria una serie temporale.
def difference(data, interval):
    return np.array([data[i] - data[i - interval] for i in range(interval, len(data))])


def invert_difference(original_data, diff_data, interval):
    # Ricostruisce la serie originale a partire dalla serie differenziata
    inverted = [diff_data[i] + original_data[i] for i in range(interval)]

    for i in range(interval, len(diff_data)):
        inverted.append(diff_data[i] + inverted[i - interval])

    return np.array(inverted)

if __name__ == "__main__":
    airline = pd.read_csv("./BoxJenkins.csv", usecols=["Passengers"])

    values = airline["Passengers"].to_numpy()

    training_set = values[:-12]
    test_set = values[-12:]

    print(f"dt: {values.shape}")
    print(f"train: {training_set.shape}")
    print(f"test: {test_set.shape}")

    training_log_set = np.log(training_set)
    training_diff1_log_set = difference(training_log_set, 1)
    training_diffm_diff1_log_set = difference(training_diff1_log_set, 12)

    plt.figure("training and test")
    plt.plot(training_set, color="blue", label="training")
    plt.plot(np.arange(len(training_set), len(training_set) + len(test_set)), test_set, color="red", label="test")
    plt.legend()

    plt.figure("log, diff1, diffm")
    plt.plot(training_log_set, color="red", label="log")
    plt.plot(training_diff1_log_set, color="green", label="diff1_log")
    plt.plot(training_diffm_diff1_log_set, color="blue", label="diffm_diff1_log")
    plt.legend()

    print(np.average(training_diffm_diff1_log_set))

    # Aggiunge 12 valori futuri pari a zero nella serie differenziata
    predicted_diffm_diff1_log_set = np.append(training_diffm_diff1_log_set, np.zeros(12))

    print(f"prediction: {predicted_diffm_diff1_log_set.shape}")

    predicted_diff1_log_set = invert_difference(
        training_diff1_log_set,
        predicted_diffm_diff1_log_set,
        12
    )

    predicted_log_set = invert_difference(
        training_log_set,
        predicted_diff1_log_set,
        1
    )

    predicted_set = np.exp(predicted_log_set)

    plt.figure("inv_log, inv_diff1, inv_diffm")
    plt.plot(predicted_set, color="red", label="inv_log")
    plt.plot(predicted_log_set, color="green", label="inv_diff1")
    plt.plot(predicted_diff1_log_set, color="blue", label="inv_diffm")
    plt.legend()

    plt.figure("actual, predicted")
    display_predicted = predicted_set[-12:]
    plt.plot(display_predicted, color="red", label="predicted")
    plt.plot(test_set, color="green", label="actual")
    plt.legend()

    plt.show()