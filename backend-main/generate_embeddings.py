import pandas as pd

df = pd.read_csv('wiki.csv', nrows=1000)

documents = df['text'].tolist()

def recursive_split(document: str) -> list[str]:
    """Recursively splits a document into smaller chunks based on delimiters.

    Args:
        document: The input document string.

    Returns:
        A list of strings, where each string is a chunk of the document.
    """
    strings = recursive_split_one_layer(document, "\n\n")
    strings = [recursive_split_one_layer(doc, "\n") for doc in strings]
    strings = [chunk for doc in strings for chunk in doc]
    strings = [recursive_split_one_layer(doc, " ") for doc in strings]
    strings = [chunk for doc in strings for chunk in doc]
    return strings

def recursive_split_one_layer(document: str, delimiter: str) -> list[str]:
    """Splits a document into smaller chunks based on a delimiter, ensuring each chunk is no longer than 1000 characters.

    Args:
        document: The input document string.
        delimiter: The delimiter to split the document by.

    Returns:
        A list of strings, where each string is a chunk of the document.
    """
    strings = document.split(delimiter)
    result = []
    current_string = ""

    for string in strings:
        if len(current_string) + len(string) <= 2000:
            current_string += string + delimiter
        else:
            result.append(current_string)
            current_string = string + delimiter

    if current_string:
        result.append(current_string)

    return result

def chunked(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

# Example usage
docs_split = [recursive_split(doc) for doc in documents]
chunks = [("search_document: " + chunk) for doc in docs_split for chunk in doc]
chunks = list(chunked(chunks, 5))

import requests
import json

def get_embeddings(input_data):
    headers = {'Content-Type': 'application/json'}
    data = {
        "model": "nomic-embed-text",
        "input": input_data
    }
    response = requests.post("http://127.0.0.1:11434/api/embed", headers=headers, data=json.dumps(data))
    embeddings = response.json()
    print(len(embeddings["embeddings"][0]))
    return [ [float(value) for value in embedding] for embedding in embeddings["embeddings"]]

vectorDB : dict[str, list[float]] = {}

from tqdm import tqdm

for docs in tqdm(chunks, desc="Processing documents", total=len(chunks)):
    for k, v in zip(docs, get_embeddings(docs)):
        vectorDB[k] = v

import struct

# write json to file
with open('vectorDB.bin', 'wb') as f:
    length = len(vectorDB)
    # write length to file
    f.write(length.to_bytes(8, byteorder='big'))
    for k, v in vectorDB.items():
        # write key length to file
        f.write(len(k.encode('utf-8')).to_bytes(8, byteorder='big'))
        # write key to file
        f.write(k.encode('utf-8'))
        # write value length to file
        f.write(len(v).to_bytes(8, byteorder='big'))
        # write value to file
        for value in v:
            f.write(struct.pack('d', value))

print("complete")