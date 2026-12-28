# -*- coding: utf-8 -*-
"""
Created on Thu Dec 24 17:51:13 2026

@author: kiara

Purpose: This code is responsible for processing 1 json folder and 1 wav folder.
Each had the following contents:
       [json folder]                    [wav folder]           
  |    Normal Record    |         |    Normal Record    |
  | Poor Quality Record |         | Poor Quality Record |
  |      CAS Record     |
  |      DAS Record     |         |      DAS Record     |
The code is meant to detect the missing wav file and skip the respective json file.
Additionally, it should reject the poor quality record and its respective wav file.
Then with the remaining files, it will resample the signal at 8kHz and decrease the sample bit representation to 16 bits.
Then it plots a graph comparing the signal before and after the sample precision reduction
"""

from pathlib import Path
import librosa
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import json
from pandas.api.types import is_integer_dtype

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

def show_compare(data, filtered):
    #source: https://www.geeksforgeeks.org/data-science/signal-filtering-with-scipy/
    t = np.arange(len(data)) / 8000
    #plotting fitered and unfiltered signal
    plt.figure(figsize=(10,4))
    plt.plot(t, data, label='Original Signal', color='red', alpha=0.7)
    plt.plot(t, filtered, label='Low Bit Signal', color='blue',  alpha=0.7)
    plt.title('Bit Depth Impact')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.show()
   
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

def main():
    #saying the path to the training json folder in the SPRS folder
    wav_folder = Path("C:/Users/kiara/Documents/ECNG/Y4S1/ECNG3020/temp_wav")    
    json_folder = Path("C:/Users/kiara/Documents/ECNG/Y4S1/ECNG3020/temp_json")    
    
    # Loop through all files in the json folder
    for json_path in json_folder.glob("*.json"):  # Only process JSON files
        try:
            #skipping poor quality files
            with open(json_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            if metadata.get("record_annotation") == "Poor Quality":
                print(f"Skipping {json_path.name}: Poor Quality")
                continue
            
            #since the wav files and json files share the same name
            wav_path = wav_folder / f"{json_path.stem}.wav"
            #ensuring that the json file has an associated wav file
            if not wav_path.exists():
                print(f"No matching wav for {json_path.name}")
                continue
            
            #extracting json and wav info
            print(f"Processing {json_path.name}")
            df = read_json_file(json_path)
            data, sr = librosa.load(wav_path, sr=8000)  #sampling the audio file at 8kHz
            
            #changing the bit depth of the sample
            bit_depth=4
            low_bit_data= change_bit_depth(data, bit_depth)
            show_compare(data,low_bit_data)        
    
        except FileNotFoundError:
            print(f"Error: The file at {wav_path} was not found.")
        except PermissionError:
            print(f"Error: You don’t have permission to read {wav_path}.")
        except Exception as e:
            print(f"Unexpected error: {e}")
        
main()
