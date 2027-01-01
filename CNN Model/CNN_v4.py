# -*- coding: utf-8 -*-
"""
Created on Wed Dec 30 00:01:54 2026

@author: kiara

Improvements from previous version:
    - repeated fixed seed runs
    - spliting the training set into training and validation
    - removed the class weights
    - decreased the learning rate from 0.001 to 0.0001

Purpose: This code takes the full SPRSound 2022 training and testing json and wav folders.
It does the following functions to each folder: 
    - Reads in the json file
    - Filters out the poor quality records
    - Verfies that each json file has an associated wav file
    - Uses the start and end timestamps to segment the audio
    - Filters each segment using a 5th-order Butterworth bandpass filter
    - Normalizes the amplitude of each segment using z-score normalization
    - Standardizes the segment length to 2s.
        ~ If it is shorter then zero padding is used.
        ~ If it is longer then it is cropped to 2s.
    - Uses MFCC to extract the features from the audio signal
    - Creates a CNN model using the training MFCC outputs
    - Displays the parameter count of the model
Then it does the following
    - Creates a CNN model using the training MFCC outputs
    - Displays the parameter count of the model
    - Trains the model using early stop and class weights
    - States the F1 score, specificity and average score evaluations
    - Vizualises the model accuracy and model loss for each iteration
    - Visualizes the confusion matrix
"""

from pathlib import Path
import librosa
import numpy as np
import pandas as pd
import json
from pandas.api.types import is_integer_dtype
from scipy.signal import butter, filtfilt
from scipy.stats import zscore
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def read_json_file(file_path):
    all_data = []   # using this to collect data from each JSON file

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # If JSON is a list of dicts, extend the list
            if isinstance(data, list):
                all_data.extend(data)
            # If JSON is a single dict, append it
            elif isinstance(data, dict):
                all_data.append(data)
    except FileNotFoundError:
        print(f"Error: The file at {file_path} was not found.")
    except PermissionError:
        print(f"Error: You don’t have permission to read {file_path}.")
    except Exception as e:
        print(f"Unexpected error: {e}")
    # Convert the collected list of dicts into a pandas DataFrame
    df = pd.DataFrame(all_data)
    # Expand the list of dicts in 'event_annotation' into separate rows
    df_exploded = df.explode("event_annotation").reset_index(drop=True)
    # Normalize the nested dicts into columns
    event_df = pd.json_normalize(df_exploded["event_annotation"])
    # Merge back with the original record_annotation if needed
    final_df = pd.concat([df_exploded.drop(columns=["event_annotation"]), event_df], axis=1)

    #Converting start and end timestamps to int
    #converting start to int
    final_df["start"] = pd.to_numeric(final_df["start"].astype("string").str.strip(),errors="coerce").astype("Int64")
    assert is_integer_dtype(final_df["start"].dtype)
    #converting end to int
    final_df["end"] = pd.to_numeric(final_df["end"].astype("string").str.strip(),errors="coerce").astype("Int64")
    assert is_integer_dtype(final_df["end"].dtype)

    return final_df

def segment_data(audio, df, sr):
    segments = []
    #iterating through the timestamps in the json file
    for _, row in df.iterrows():
        #finding the array index cooresponding to the start and end timestamps
        start_sample = int(row["start"] * sr / 1000)
        end_sample = int(row["end"] * sr / 1000)

        #sgmenting the audio
        segment = audio[start_sample:end_sample]

        segments.append({"signal": segment,
                        "type": row["type"],
                        "start_ms": row["start"],
                        "end_ms": row["end"] })
    return segments

def std_data(segment, sr, avg, start, end):
    #calculating event duration
    dur=end-start
    #print(f"dur= {dur}")        #checking duration before it assesses it
    if (dur<avg):
        #print("segment is less than 1.3")
        pad_dur=avg-dur        #finding out how much time I need to add in to hit 1.3s
        pad_no= int(pad_dur * sr / 1000)    #calculating how much frames I need to get the 1.3s
        #zero padding
        segment=np.pad( segment, pad_width=(0,pad_no), mode="constant")
        #show_wav(seg["signal"])
    elif (dur>avg):
        #print(f"segment is more than 1.3: {dur}")
        #truncation/ cutting off the end of the segment
        window_size = int(avg * sr / 1000)
        segment = segment[:window_size]
        
    return segment

def wav_filter(data,fs):
    #source: https://www.geeksforgeeks.org/data-science/signal-filtering-with-scipy/
    lowcut=50         #specifying the lower cut off
    highcut=2500        #specifying the higher cut off
    order=5     #order of filter
    
    nyq = 0.5 * fs      #finding nyquist frequency
    low = lowcut / nyq  #lower end of the critical frequency
    high = highcut / nyq
    
    b, a = butter(order, [low, high], btype='band')     #butterworth bandpass filter
    
    return filtfilt(b, a, data)

def change_bit_depth(audio, bit_depth):
    if not isinstance(bit_depth, (int, np.integer)) or not 2 <= bit_depth <= 32:
        raise ValueError("bit_depth must be an integer between 2 and 32")

    # Ensure samples are within the valid audio amplitude range
    audio = np.clip(audio, -1.0, 1.0)

    # Calculate quantization levels
    max_val = 2 ** (bit_depth - 1) - 1
    min_val = -(2 ** (bit_depth - 1))

    # Quantize audio samples
    audio_quantized = np.round(audio * max_val)
    audio_quantized = np.clip(audio_quantized, min_val, max_val)

    # Convert back to normalized floating-point values
    audio_quantized = audio_quantized / max_val

    return audio_quantized.astype(np.float32)

def signal_processing(wav_folder, json_folder, sr, bits):
    #creating lists to hold the MFCCs and their label for the CNN
    l_mfcc=[]
    l_type=[]
    
    # Loop through all files in the json folder
    for json_path in json_folder.glob("*.json"):  # Only process JSON files
        try:
            #skipping poor quality files
            with open(json_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            if metadata.get("record_annotation") == "Poor Quality":
                #print(f"Skipping {json_path.name}: Poor Quality")
                continue
            
            #since the wav files and json files share the same name
            wav_path = wav_folder / f"{json_path.stem}.wav"
            #ensuring that the json file has an associated wav file
            if not wav_path.exists():
                #print(f"No matching wav for {json_path.name}")
                continue
            
            #extracting json and wav info
            #print(f"Processing {json_path.name}")
            df = read_json_file(json_path)
            data, sr = librosa.load(wav_path, sr=sr)
            
            #changing the bit depth of the sample
            data= change_bit_depth(data, bits)
            
            #chosen standard duration each event for the SPRSound dataset
            dur=2000
            #converting the 25ms window to a number of samples
            frame_length_ms = 25
            win_length = int(frame_length_ms * sr / 1000)
            #converting the 5ms window to a number of samples
            hop_length_ms = 5
            hop_length = int(hop_length_ms * sr / 1000)
            
            #signal processing
            segments= segment_data(data, df, sr)
            for seg in segments:
                #filtering signal
                seg["signal"]=wav_filter(seg["signal"],sr)
                #normalizing signal
                seg["signal"]=zscore(seg["signal"])
                #standardizing the segments using the average event duration
                seg["signal"]=std_data(seg["signal"],sr, dur, seg["start_ms"], seg["end_ms"])
                #performing the mfcc feature extraction
                mfcc = librosa.feature.mfcc(y=seg["signal"],
                                            sr=sr,
                                            n_mfcc=30,
                                            n_fft=256,
                                            win_length=win_length,
                                            hop_length=hop_length,
                                            n_mels=40 )
                mfcc=mfcc.T         #transposing the columns in the MFCC for the CNN model
                l_mfcc.append(mfcc)      #placing the mfcc in the list
                if seg["type"]=="Normal":
                    l_type.append(0)         #0 for normal type
                else:
                    l_type.append(1)         #1 for adventitious type
        except FileNotFoundError:
            print(f"Error: The file at {wav_path} was not found.")
        except PermissionError:
            print(f"Error: You don’t have permission to read {wav_path}.")
        except Exception as e:
            print(f"Unexpected error: {e}")
     
    #converting the x and y lists to numpy arrays for the ML model
    l_mfcc=np.array(l_mfcc, dtype=np.float32)
    l_type=np.array(l_type, dtype=np.int32)
        
    return l_mfcc, l_type

def create_cnn(input_shape):
    model = models.Sequential([
        #stating the input layer
        layers.Input(shape=input_shape),

        #making the 1st convolutional block
        layers.Conv1D(32, kernel_size=3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling1D(pool_size=2),

        #making the 2nd convolutional block
        layers.Conv1D(64, kernel_size=3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling1D(pool_size=2),

        #making the 3rd convolutional block
        layers.Conv1D(128, kernel_size=3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling1D(pool_size=2),

        #converting into a 1D vector
        layers.GlobalAveragePooling1D(),
        #the fully connected layer
        layers.Dense(32, activation="relu"),
        #the dropout layer (not needed for deployment)
        layers.Dropout(0.2),
        #the classification layer doing the binary classification
        layers.Dense(1, activation="sigmoid")
    ])

    # Configure training
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),    #default learning rate
        loss="binary_crossentropy",     #measures loss for classification tasks
        metrics=[
            tf.keras.metrics.BinaryAccuracy(), 
            tf.keras.metrics.Precision(), 
            tf.keras.metrics.Recall()]            #tracks model accuracy, recall and precision during trainging
    )
    return model

def main():
    #stating the sample rate
    sample_rate=8000 #sampling the audio file at 8kHz
    bit_depth=16
    seeds=[16, 42, 78]   #set of fixed seeds to make model reproducible 
    #initializing all the metrics to 0
    acc = prec = recall = specificity = avg_score = f1_score = []
    
    #saying the path to the training json folder in the SPRS folder
    tr_wav_folder = Path("C:/Users/kiara/Documents/ECNG/Y4S1/ECNG3020/SPRSound-main/BioCAS2022/train2022_wav")    
    tr_json_folder = Path("C:/Users/kiara/Documents/ECNG/Y4S1/ECNG3020/SPRSound-main/BioCAS2022/train2022_json")    
    #sending all the signals in the folder through the signal processing and feature extraction pipeline
    tr_mfcc,tr_type= signal_processing(tr_wav_folder, tr_json_folder, sample_rate, bit_depth)
   
    #spiliting the training folder into training and validation
    tr_mfcc, val_mfcc, tr_type, val_type = train_test_split(
        tr_mfcc,
        tr_type,
        test_size=0.2,      #20% of the training data is for validation now
        random_state=42,    #ensuring the same random split for each run
        stratify=tr_type
        )
    
   #ensuring it is the expected size
    print("Training MFCC array shape:", tr_mfcc.shape)
    print("Training Type array shape:", tr_type.shape)
    print("Validation MFCC array shape:", val_mfcc.shape)
    print("Validation Type array shape:", val_type.shape)
    
    #saying the path to the inter-test json folder in the SPRS folder
    te_wav_folder = Path("C:/Users/kiara/Documents/ECNG/Y4S1/ECNG3020/SPRSound-main/BioCAS2022/test2022_wav")    
    te_json_folder = Path("C:/Users/kiara/Documents/ECNG/Y4S1/ECNG3020/SPRSound-main/BioCAS2022/test2022_json/inter_test_json")    
    #sending all the signals in the folder through the signal processing and feature extraction pipeline
    te_mfcc,te_type= signal_processing(te_wav_folder, te_json_folder, sample_rate, bit_depth)  
    
    #ensuring it is the expected size
    print("Testing MFCC array shape:", te_mfcc.shape)
    print("Testing Type array shape:", te_type.shape)
    
    #computing the shape of the training mfcc
    input_shape=tr_mfcc.shape[1:]
    
    for seed in seeds:
        tf.keras.utils.set_random_seed(seed)
        #creating the model
        model=create_cnn(input_shape)
        
        #displaying the parameter count of the model
        model.summary()
        
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
            )
        
        #training the model
        history=model.fit(
            tr_mfcc,
            tr_type,
            epochs=25,
            batch_size=32,
            validation_data=(val_mfcc, val_type),
            callbacks=[early_stopping]
            )

        #plotting the training history of epoch vs accuracy
        plt.plot(history.history['binary_accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_binary_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend(loc='lower right')
        plt.show()
        
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc='upper right')
        plt.show()
        
        #making a confusion matrix (adapted from: https://www.geeksforgeeks.org/machine-learning/how-to-plot-confusion-matrix-with-labels-in-sklearn/)
        #generating predictions
        y_prob = model.predict(te_mfcc).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        #creating the confusion matrix
        cm = confusion_matrix(te_type, y_pred, labels=[0, 1])
        #the names on the graph
        class_names = ["Normal", "Adventitious"]
        #making the plot
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=class_names
            )
        disp.plot(cmap=plt.cm.Blues, values_format="d")
        plt.title("CNN Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.show()
        
        #evaluation
        it_loss, it_acc, it_prec, it_recall = model.evaluate(te_mfcc, te_type)
        #getting the values from the confusion matrix
        tn, fp, fn, tp = cm.ravel()
        it_specificity = tn / (tn + fp)
        it_avg_score = (it_recall + it_specificity) / 2
        it_f1 = 2 * (it_prec * it_recall) / (it_prec + it_recall) if (it_prec + it_recall) > 0 else 0
        
        print(f"Seed {seed} accuracy: {it_acc * 100:.2f}%")
        print(f"Seed {seed} precision: {it_prec:.4f}")
        print(f"Seed {seed} recall: {it_recall:.4f}")
        print(f"Seed {seed} f1 score: {it_f1:.4f}")
        print(f"Seed {seed} Specificity: {it_specificity:.4f}")
        print(f"Seed {seed} Average Score: {it_avg_score:.4f}")
        
        acc.append(it_acc)
        prec.append(it_prec)
        recall.append(it_recall)
        f1_score.append(it_f1)
        specificity.append(it_specificity)
        avg_score.append(it_avg_score)
    
    print(f"Average accuracy: {np.mean(acc) * 100:.2f}%")
    print(f"Average precision: {np.mean(prec):.4f}")
    print(f"Average recall: {np.mean(recall):.4f}")
    print(f"Average f1 score: {np.mean(f1_score):.4f}")
    print(f"Average Specificity: {np.mean(specificity):.4f}")
    print(f"Average Average Score: {np.mean(avg_score):.4f}")
    
main()

