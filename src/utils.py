"""Configuration loading and logging utilities for NeuroMPET."""

import argparse
import datetime
import importlib.util
import inspect
import json
import os
import sys


class BaseCog:
    """
    Shared working-directory setup and configuration-loading utilities.
    """

    def __init__(self, **kwargs):
        """
        Instantiate the BaseCog class.
        """
        # Define working directories and log files
        self.base_dir = os.getcwd()
        self.log_dir = os.path.join(self.base_dir, "logs")
        self.log_fpath = os.path.join(self.log_dir, "log.txt")
        self.errors_fpath = os.path.join(self.base_dir, "errors.txt")

        # Dictionary to store resolved parameters
        self.parameters = {}

    def load_config(self, config_fpath=None):
        """
        Load the configuration file dynamically as a module.

        Parameters:
        ---
        config_fpath (str): Path to the configuration file

        Returns:
        ---
        dict: Dictionary of configuration parameters
        """
        if os.path.exists(config_fpath):
            # Dynamically import the config file as a module
            spec = importlib.util.spec_from_file_location("config", config_fpath)
            config = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(config)

            # Return the loaded module's dictionary
            return {key: getattr(config, key)
                    for key in dir(config)
                    if not key.startswith("__")}

    def load_parameters(self, config_fpath=None, config=None):
        """
        Resolve parameters using command-line arguments, then properties, then config defaults.

        Parameters:
        ---
        config_fpath (str): Path to the configuration file
        config (dict): Pre-loaded configuration dictionary

        Returns:
        ---
        dict: Dictionary of resolved parameters
        """
        # Load the combined configuration or a single config file
        self.config = config if config is not None else self.load_config(config_fpath)

        # Parse command-line arguments
        cli_args = self.parse_command_line()

        # Load optional properties; otherwise use CLI arguments and config defaults.
        props_fpath = (cli_args.get("props_fpath")
                       or self.config["PARAMETERS"].get("props_fpath", {}).get("default"))
        properties_data = {}
        if props_fpath:
            properties_data = self.load_properties_file(props_fpath)

        # Parameter precedence: CLI > properties > config defaults
        self.parameters = {}
        for param, param_config in self.config["PARAMETERS"].items():
            value = cli_args.get(param)
            if value is None:
                value = properties_data.get(param)
            if value is None:
                value = param_config.get("default")

            # Convert string-based lists if necessary
            if param_config["type"] is list and isinstance(value, str):
                try:
                    value = json.loads(value)  # Decode the JSON list
                except json.JSONDecodeError:
                    raise ValueError(f"Parameter '{param}' should be a valid JSON list (e.g., '[2, 2]').")

            # File collections accept either paths or JSON lists of paths
            if param_config.get("allow_list"):
                if isinstance(value, str) and value.lstrip().startswith("["):
                    value = json.loads(value)
                if isinstance(value, list):
                    if not all(isinstance(path, str) for path in value):
                        raise ValueError(f"Parameter '{param}' must contain file paths.")
                    self.parameters[param] = value
                    continue

            # Type checking
            if value is not None and not isinstance(value, param_config["type"]):
                raise ValueError(f"Parameter '{param}' must be type {param_config['type'].__name__}.")

            # If no value is provided and no default exists, raise an error
            if "default" not in param_config and value is None:
                raise ValueError(f"Parameter '{param}' is required but missing.")

            # Save the resolved value
            self.parameters[param] = value

        return self.parameters

    def str_to_bool(self, value):
        """
        Convert a string to a boolean, or return an existing boolean unchanged.

        Parameters:
        ---
        value (str or bool): String to convert or boolean to return unchanged

        Returns:
        ---
        bool: Converted boolean value
        """
        if isinstance(value, bool):
            return value
        if value.lower() in {"true", "t", "yes", "y", "1"}:
            return True
        elif value.lower() in {"false", "f", "no", "n", "0"}:
            return False
        else:
            raise argparse.ArgumentTypeError(f"Invalid boolean value: '{value}'")

    def parse_command_line(self):
        """
        Parse command-line arguments into a dictionary.

        Returns:
        ---
        dict: Dictionary of parsed command-line arguments
        """
        parser = argparse.ArgumentParser()

        # Dynamically add arguments based on the configuration
        for param_name, param_info in self.config["PARAMETERS"].items():
            param_type = param_info.get("type", str)

            # Handle boolean parameters explicitly
            if param_type is bool:
                parser.add_argument(f"--{param_name}",
                                    type=self.str_to_bool,
                                    required=False,
                                    help=param_info.get("help"))
            # Handle list parameters supplied as JSON strings
            elif param_type is list:
                parser.add_argument(f"--{param_name}",
                                    type=str,
                                    required=False,
                                    help=param_info.get("help"))
            else:
                parser.add_argument(f"--{param_name}",
                                    type=param_type,
                                    required=False,
                                    help=param_info.get("help"))

        # Parse all arguments against the combined configuration
        args = parser.parse_args()
        parsed_args = vars(args)

        # Convert JSON-like strings into actual lists
        for param_name, param_info in self.config["PARAMETERS"].items():
            if param_info["type"] is list and param_name in parsed_args and parsed_args[param_name]:
                try:
                    # Ensure input is JSON-parsable and starts with '[' and ends with ']'
                    if (isinstance(parsed_args[param_name], str)
                        and parsed_args[param_name].startswith("[")
                        and parsed_args[param_name].endswith("]")):
                        parsed_args[param_name] = json.loads(parsed_args[param_name])

                        # Validate that the decoded value is a list
                        if not isinstance(parsed_args[param_name], list):
                            raise ValueError(f"Parameter '{param_name}' must be a list.")

                        # Reject mixtures of lists and non-list elements
                        if any(isinstance(item, list) for item in parsed_args[param_name]):
                            if not all(isinstance(item, list) for item in parsed_args[param_name]):
                                raise ValueError(f"Parameter '{param_name}' must be a list of lists "
                                                 "or a flat list, not mixed.")

                    else:
                        raise ValueError(f"Parameter '{param_name}' must be a valid JSON list "
                                         "(e.g., '[2, 2]' or '[[2, 2], [2, 2]]').")
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON format for '{param_name}': "
                                     f"{parsed_args[param_name]}. Error: {e}")

        return parsed_args

    def load_properties_file(self, properties_fpath):
        """
        Load parameters from a properties JSON file.

        Parameters:
        ---
        properties_fpath (str): Path to the properties JSON file

        Returns:
        ---
        dict: Dictionary of parameters loaded from the properties file
        """
        if not os.path.exists(properties_fpath):
            raise FileNotFoundError(f"Properties file not found: {properties_fpath}")

        with open(properties_fpath, "r") as json_file:
            return json.load(json_file)


class Loggers(BaseCog):
    """
    Logging utilities for NeuroMPET.
    """

    def __init__(self, **kwargs):
        """
        Instantiate the Loggers class.
        """
        super().__init__(**kwargs)

    def now_time(self):
        """
        Return the current local date and time as DD-MM-YYYY HH:MM.

        Returns:
        ---
        str: Current local date and time formatted as DD-MM-YYYY HH:MM
        """
        now = datetime.datetime.now()
        now_formatted = now.strftime("%d-%m-%Y %H:%M")
        return now_formatted

    def tidy_up_logs(self):
        """
        Remove previous execution and error logs and the success marker.
        """
        # Tidy up log files from previous runs
        for f in [self.log_fpath,
                  self.errors_fpath,
                  os.path.join(self.base_dir, "results.txt")]:
            if os.path.exists(f):
                os.remove(f)

    def plugin_log(self, msg, stamp=None, **kwargs):
        """
        Records messages into log file

        Parameters:
        ---
        msg (str): Message to print/log
        stamp (str): Include a custom stamp
        """
        if stamp:
            log_msg = f"[ {stamp} | {self.now_time()} ] {msg}"
        else:
            log_msg = f"[ Log | {self.now_time()} ] {msg}"

        print(log_msg, end="\n")

        # Check if running inside a Jupyter Notebook
        in_jupyter = "ipykernel" in sys.modules

        # Add to log file unless inside a Jupyter Notebook
        if self.log_fpath is not None and not in_jupyter:
            os.makedirs(self.log_dir, exist_ok=True)
            if os.path.exists(self.log_fpath):
                append_write = "a"
            else:
                append_write = "w"
            with open(self.log_fpath, append_write) as log_file:
                print(log_msg, file=log_file)

    def verbose_log(self, msg, **kwargs):
        """
        Record detailed messages only when verbose logging is enabled.

        Parameters:
        ---
        msg (str): Message to print/log
        """
        if getattr(self, "parameters", {}).get("verbose", False):
            self.plugin_log(msg, stamp="Verbose", **kwargs)

    def errors(self, msg, stamp=None, **kwargs):
        """
        Log an error message and exit.

        Parameters:
        ---
        msg (str): Error message to print/log
        stamp (str): Include a custom stamp
        """
        # Get error info
        caller = inspect.stack()
        caller_func = caller[1][3]
        caller_file = caller[1][1]

        # Format the error message with timestamp and caller details
        if stamp:
            err_msg = f"[ {stamp} | {self.now_time()} | Error {caller_func}({caller_file}) ] {msg}"
        else:
            err_msg = f"[ Error | {self.now_time()} | {caller_func}({caller_file}) ] {msg}"

        # Print error
        print(err_msg)

        # Check if running inside a Jupyter Notebook
        in_jupyter = "ipykernel" in sys.modules

        # Add to error log file unless inside a Jupyter Notebook
        if self.errors_fpath is not None and not in_jupyter:
            if os.path.exists(self.errors_fpath):
                append_write = "a"
            else:
                append_write = "w"
            with open(self.errors_fpath, append_write) as error_file:
                error_file.write("%s\n" % (err_msg))

        # Exit with an error status
        sys.exit(1)

    def log_options(self, params):
        """
        Record plugin inputs and parameters in an options.txt file.

        Parameters:
        ---
        params (dict): Parameters to log
        """
        # Define and save input parameters
        options_fpath = os.path.join(self.log_dir, "options.txt")
        if os.path.exists(options_fpath):
            os.remove(options_fpath)

        # Iterate through parameters
        with open(options_fpath, "w") as options_file:
            for param_name, param_value in params.items():
                # Format the output line
                output_line = f"{param_name}={param_value}"
                options_file.write(f"{output_line}\n")

    def log_success(self):
        """
        Record success in results.txt file.
        """
        # Define and save success message
        results_fpath = os.path.join(self.base_dir, "results.txt")
        if os.path.exists(results_fpath):
            os.remove(results_fpath)

        # Write success message to results.txt
        with open(results_fpath, "w") as results_file:
            results_file.write("Plugin has executed successfully\n")
