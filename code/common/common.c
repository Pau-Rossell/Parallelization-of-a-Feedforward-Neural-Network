/*
 *  common.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: 31 gen. 2019
 *  Last modified: fall 24 (curs 24-25)
 *  Author: ecesar
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Funcions auxiliars per carregar patrons d’imatges i mesurar el temps.
 *  Cada imatge es llegeix com img_dim_x files de img_dim_y caràcters
 *  binaris, seguides de l’etiqueta de classe. Les dimensions per defecte
 *  són 32 × 32.
 *
 *  Els fitxers es llegeixen sense capçalera. Cada píxel ocupa un byte
 *  a la memòria. En el conjunt d’entrenament, l’etiqueta identifica
 *  la sortida que ha d’activar-se. En el conjunt de prova, l’etiqueta
 *  es guarda a Validation per poder-la comparar amb la predicció.
 */
#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * @brief Llegeix els píxels d'una imatge binària.
 *
 * @details Llegeix img_dim_x files de img_dim_y caràcters. Comprova que els
 * píxels siguin zeros o uns i els converteix en valors numèrics dins
 * d'un vector contigu. L'etiqueta es llegeix a loadPatternSet(). Si hi ha
 * una fila incompleta o amb un format incorrecte, atura el programa.
 *
 * @param fd Fitxer obert i posicionat a l'inici de la imatge.
 * @return Punter al vector de píxels, o NULL si no es pot reservar memòria.
 */
char* readImg(FILE* fd) {
    char* img = malloc((size_t)img_dim_x * img_dim_y);
    if (img == NULL)
        return NULL;

    char row[img_dim_y + 3];  // Espai per als píxels, el final de línia i el caràcter nul.

    for (int i = 0; i < img_dim_x; i++) {
        if (fgets(row, sizeof row, fd) == NULL ||
            strspn(row, "01") != (size_t)img_dim_y ||
            (row[img_dim_y] != '\n' &&
             !(row[img_dim_y] == '\r' && row[img_dim_y + 1] == '\n'))) {
            free(img);
            fprintf(stderr, "Error reading image\n");
            exit(-1);
        }

        for (int j = 0; j < img_dim_y; j++)
            img[(size_t)i * img_dim_y + j] = row[j] - '0';
    }

    return img;
}

/**
 * @brief Carrega les imatges i les etiquetes d'un conjunt de patrons.
 *
 * @details Llegeix cada imatge i l'etiqueta que la segueix al fitxer.
 * Reinicia desired_outputs[i] per a cada imatge llegida. En entrenament,
 * hi posa un 1 a la posició de la classe. En prova, desa l'etiqueta
 * a Validation[i].
 *
 * @param nf Nombre de patrons que cal llegir.
 * @param fname Camí del fitxer de patrons.
 * @param trainS Valor diferent de zero per a entrenament i zero per a prova.
 * @return Vector de punters a les imatges, o NULL si el fitxer no es pot
 * obrir, falla la reserva d'una imatge o no es pot llegir una etiqueta.
 */
char** loadPatternSet(int nf, char* fname, int trainS) {
    char** tset;
    FILE* fd;
    int c;

    if ((fd = fopen(fname, "rb")) == NULL)
        return NULL;

    tset = (char**)malloc(nf * sizeof(char*));
    int error = 0;

    for (int i = 0; i < nf; i++) {
        if ((tset[i] = readImg(fd)) == NULL) {
            error = 1;
            break;
        }
        memset(desired_outputs[i], 0, num_out_layer * sizeof(float));
        if (fscanf(fd, "%d\n", &c) != 1) {
            error = 1;
            break;
        }
        if (trainS)
            desired_outputs[i][c] = 1.0;
        else
            Validation[i] = c;
    }
    fclose(fd);
    if (error)
        return NULL;
    return tset;
}

/**
 * @brief Mostra els píxels d'un patró d'entrenament i la sortida esperada.
 *
 * @details Imprimeix 1.024 píxels i deu valors de sortida, d'acord amb les
 * dimensions i el nombre de classes de la configuració per defecte.
 *
 * @param Img Vector de píxels de la imatge.
 * @param x Índex del patró dins del conjunt d'entrenament.
 */
void printImg(char* Img, int x) {
    printf("Pattern:\n");
    for (int i = 0; i < 1024; i++) {
        printf("%c", Img[i] + '0');
        if ((i != 0) && !(i % 32))
            printf("\n");
    }
    printf("\nTarget:\n");
    for (int i = 0; i < 10; i++)
        printf("%f ", desired_outputs[x][i]);
    printf("\n");
}

/**
 * @brief Calcula el temps transcorregut des de l'instant inicial.
 *
 * @param begin Instant inicial obtingut amb gettimeofday().
 * @return Diferència entre l'instant actual i l'inicial, en segons.
 */
double elapsedT(struct timeval begin) {
    struct timeval end;

    gettimeofday(&end, 0);
    long seconds = end.tv_sec - begin.tv_sec;
    long microseconds = end.tv_usec - begin.tv_usec;
    return seconds + microseconds * 1e-6;
}