import matplotlib.pyplot as plt
import re
import sys

# Define the log file name
log_file = "log.buoyantBoussinesqSimpleFoam"

# Initialize dictionaries to store iteration numbers and residuals for each variable
iterations = []
residuals = {
    'Ux': [],
    'Uy': [],
    'Uz': [],
    'p_rgh': [],
    'T': [],
    'k': [],
    'epsilon': []
}

# Regular expressions to match the start of a Time block and the residual lines
time_pattern = re.compile(r"^Time = (\d+)")
residual_pattern = re.compile(r"Solving for ([a-zA-Z_]+), Initial residual = ([0-9.eE+-]+)")

current_time = None
print(f"Parsing {log_file}...")

try:
    with open(log_file, "r") as f:
        for line in f:
            # Check for Time iteration
            time_match = time_pattern.match(line)
            if time_match:
                current_time = int(time_match.group(1))
                iterations.append(current_time)
                # Ensure all lists stay synced even if a variable isn't solved in a step
                for key in residuals.keys():
                    if len(residuals[key]) < len(iterations) - 1:
                        # If a value is missing, duplicate the last one or append None (ignoring missing for simplicity here)
                        pass
                continue
            
            # Check for Residuals
            if current_time is not None:
                res_match = residual_pattern.search(line)
                if res_match:
                    variable = res_match.group(1)
                    res_value = float(res_match.group(2))
                    
                    if variable in residuals:
                        # Append only the first occurrence for this variable in this timestep
                        if len(residuals[variable]) < len(iterations):
                            residuals[variable].append(res_value)

    # Plotting
    plt.figure(figsize=(10, 6))
    
    # Define colors for clarity
    colors = ['r', 'g', 'b', 'k', 'm', 'c', 'y']
    
    for (var, values), color in zip(residuals.items(), colors):
        if values: # Only plot if we found data
            # Ensure the length matches the iterations (trim if necessary based on first occurrence logic)
            plot_len = min(len(iterations), len(values))
            plt.plot(iterations[:plot_len], values[:plot_len], label=var, color=color)

    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Initial Residual')
    plt.title('OpenFOAM Residuals')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    
    print("Saving plot to residuals_plot.png...")
    plt.savefig("residuals_plot.png", dpi=300)
    print("Plot saved successfully!")

except FileNotFoundError:
    print(f"Error: Could not find {log_file} in the current directory.")
except Exception as e:
    print(f"An error occurred: {e}")
