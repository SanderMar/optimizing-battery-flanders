class Battery:
    def __init__(
        self,
        capacity: float,
        max_input: float,
        max_output: float,
        efficiency: float,
    ) -> None:
        """
        Parameters
        ----------
        capacity: float
            The maximum capacity of the battery in kWh.
        max_input: float
            The maximum power that the battery can use to charge via its input,
            in kW.
        max_output: float
            The maximum power that the battery can deliver on its output, in kW.
        efficiency: float
            The efficiency of the battery, a value between 0 and 1.
        """
        self.cap = capacity
        self.input_max = max_input
        self.output_max = max_output
        self.efficiency = efficiency

    def full(self, soc: float) -> bool:
        return soc == self.cap

    def get_power(self, p: float = 1):
        """
        Get the percentage of the maximum power that can be used to
        charge/discharge the battery. Values should be between -1 and 1.
        Returns the maximum power that can be used in kW. Positive values
        indicate charging, negative values indicate discharging.
        """
        assert -1 <= p <= 1, f"Power percentage {p} out of range [-1, 1]"
        max_power = self.input_max if p > 0 else self.output_max
        return max_power * p

    def meet_load(
        self, soc: float, load: float, dt: float = 0.25
    ) -> tuple[float, float]:
        """
        Use the battery to try and meet the specified energy load.
        A positive load indicates energy to be charged to the battery,
        while a negative load indicates energy to be discharged from the battery.

        Parameters
        ----------
        soc: float
            The state of charge (kWh) of the battery before charging/discharging.
        load: float
            The amount of energy (kWh) to be charged/discharged.
            Positive values indicate charging, negative values indicate discharging.
        dt: float, default=0.25 (=15 minutes)
            The time delta in hours over which the load is applied.

        Returns
        -------
        float
            The new state of charge of the battery.
        float
            The amount of energy (kWh) actually charged/discharged.
        """
        to_call = self.charge if load > 0 else self.discharge
        soc, e = to_call(soc, abs(load), dt)
        e = e if load > 0 else -e
        return soc, e

    def charge(
        self, soc: float, e: float | None = None, dt: float = 0.25
    ) -> tuple[float, float]:
        """
        Try to charge the battery with the specified amount of energy.
        The charge is limited by the battery specifications and state.

        Parameters
        ----------
        soc: float
            The state of charge (kWh) of the battery before charging.
        e: float, default=None
            The amount of energy (kWh) that can be used to charge the battery.
            If None, the maximum input power is used.
        dt: float, default=0.25 (=15 minutes)
            The time delta in hours over which the charge is applied.

        Returns
        -------
        float
            The new state of charge of the battery.
        float
            The amount of energy (kWh) actually used to charge the battery.
            Not all input energy may have been used due to the constraints.
        """
        if self.full(soc):
            # Battery is full, no charging possible.
            return soc, 0.0

        e_max = self.input_max * dt
        # Due to inefficiency, not all input energy is received
        e_internal = e_max * self.efficiency
        if e is not None:
            # A certain amount of energy is tried to be charged to the battery.
            # Because of inefficiency, not all energy is received internally.
            receive_internal = e * self.efficiency
            # Limit to the maximum input power of the battery.
            e_internal = min(e_internal, receive_internal)

        # Limit the amount of energy that can be stored (internally) by the SOC.
        e_available = self.cap - soc
        to_charge_internal = min(e_internal, e_available)
        n_soc = soc + to_charge_internal
        # Because of the inefficiency, more energy is inputted than received.
        e_used = to_charge_internal / self.efficiency
        assert n_soc <= self.cap, f"Battery capacity ({self.cap}) exceeded: {n_soc}"
        return n_soc, e_used

    def discharge(
        self, soc: float, e: float | None = None, dt: float = 0.25
    ) -> tuple[float, float]:
        """
        Try to discharge the battery to meet the specified demand.
        The discharge is limited by the battery specifications and state.

        Parameters
        ----------
        soc: float
            The state of charge (kWh) of the battery before discharging.
        e: float, default=None
            The demand (kWh) to be met by discharging the battery.
            If None, the maximum output power is used.
        dt: float, default=0.25 (=15 minutes)
            The time delta in hours over which the discharge is applied.

        Returns
        -------
        float
            The new state of charge of the battery.
        float
            The amount of energy (kWh) received from the battery.
            The demand may not have been met due to the constraints.
        """
        if soc == 0:
            # Battery is empty, no discharging possible.
            return soc, 0

        # The maximum discharge power
        e_max = self.output_max * dt
        e_internal = e_max / self.efficiency
        if e is not None:
            # We request a certain amount of energy from the battery. Because
            # of inefficiency, the internal energy demand may be higher.
            demand_internal = e / self.efficiency
            # Limit to the maximum output power of the battery.
            e_internal = min(e_internal, demand_internal)

        # The amount of energy that can be used (internally) is limited by the SoC.
        to_discharge_internal = min(e_internal, soc)
        n_soc = soc - to_discharge_internal
        # Because of the inefficiency, not all internally used energy is received.
        e_received = to_discharge_internal * self.efficiency
        assert n_soc >= 0, f"SoC below 0: {n_soc}charge"
        return n_soc, e_received
