# CST-305 Project 2 - Runge-Kutta-Fehlberg (RKF45) for ODE

## Rodrigo Gomez

## Project description
This project solves a differential equation using the Runge-Kutta-Fehlberg method in Python.

The default equation used in the assignment is:

y' = -y + ln(x), with x0 = 2, y0 = 1, and h = 0.3

The program:
- reads the ODE as input
- solves the ODE using RKF45
- compares the result with Euler's method
- compares with the exact solution for the original problem
- prints the first values in table form
- estimates local error
- measures computation time
- runs two additional test variations
- plots the numerical results

## Files
- `main.py`: main program
- `README.md`: instructions to install and run the program

## Requirements
Install the following packages:

```bash
pip install numpy matplotlib scipy