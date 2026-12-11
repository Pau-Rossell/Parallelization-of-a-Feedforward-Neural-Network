/*
 * randomizer.c
 *
 * Created: 2-11-2024
 * by: Christian Germer
 *
 *
 * funcions de aleatorietat de la xarxa Neuronal
 */

#include "randomizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * @brief Genera un valor pseudoaleatori per barrejar els patrons.
 *
 * @details Actualitza l'estat global seed amb un generador congruencial
 * lineal que fa servir aritmètica sense signe.
 *
 * @return Estat actual de seed desplaçat 16 bits a la dreta.
 */
int rando(void) {
    seed = (int)(214013u * seed + 2531011u);
    return seed >> 16;
}

/**
 * @brief Genera un valor pseudoaleatori dins de l'interval indicat.
 *
 * @details Escala el resultat de rand() a l'interval entre min i max.
 * La inicialització de pesos i biaixos fa servir aquesta funció.
 *
 * @param min Extrem inferior de l'interval.
 * @param max Extrem superior de l'interval.
 * @return Valor en coma flotant entre min i max.
 */
float random_between_two(float min, float max) {
    return ((max - min) * ((float)rand() / RAND_MAX)) + min;
}
