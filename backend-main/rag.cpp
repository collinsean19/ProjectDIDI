#include <iostream>
#include <fstream>
#include <sstream>
#include <cstring>
#include <chrono>

using namespace std;

int main(int argv, char* argc[]) {

    auto time_start = chrono::high_resolution_clock::now();

    ifstream embedding_file("wikiembedding.nsv", ios::binary);
    float embedding_test[768];
    for(int i = 0; i < 768; i++) {
        embedding_test[i] = stof(argc[i+1]);
    }

    unsigned char uuid[16];
    float embedding[768];

    unsigned char best_uuid[16];
    float best_distance = -5;

    for(int _ = 0; _ < 219605; _++) {
        embedding_file.read((char*)uuid, 16);
        embedding_file.read((char*)embedding, 768*sizeof(float));
        float distance = 0;
        for(int i = 0; i < 768; i++) {
            distance += embedding[i] * embedding_test[i];
        }
        if(distance > best_distance) {
            best_distance = distance;
            memcpy(best_uuid, uuid, 16);
        }
    }

    char str[37] = {};
    sprintf(str, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        best_uuid[0], best_uuid[1], best_uuid[2], best_uuid[3], best_uuid[4], best_uuid[5], best_uuid[6], best_uuid[7],
        best_uuid[8], best_uuid[9], best_uuid[10], best_uuid[11], best_uuid[12], best_uuid[13], best_uuid[14], best_uuid[15]);
    string uuid_str(str);

    ifstream content_file("wikicontent.nsv");

    for(int _ = 0; _ < 219605; _++) {
        string uuid_line;
        getline(content_file, uuid_line);
        uuid_line = uuid_line.substr(0, 36);
        if(uuid_line == uuid_str) {
            string content;
            getline(content_file, content);
            cout << content;
            break;
        }
        getline(content_file, uuid_line);
    }
    cout.flush();

    return 0;
}