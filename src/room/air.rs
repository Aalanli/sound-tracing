//! Absorption of sound by air, ISO 9613-1.

use crate::config::{AirConfig, BAND_CENTERS_HZ, BAND_COUNT};

/// Attenuation coefficient of a pure tone in air, dB per metre (ISO 9613-1,
/// equations 3 to 5).
///
/// The loss has three parts: the classical one (viscosity and heat
/// conduction, with rotational relaxation) growing with `f²`, and the
/// vibrational relaxation of oxygen and of nitrogen, each of which acts
/// around its relaxation frequency. Water vapour moves those frequencies,
/// which is how humidity enters.
pub(crate) fn attenuation_db_per_m(
    frequency_hz: f64,
    temperature_c: f64,
    relative_humidity_percent: f64,
    pressure_pa: f64,
) -> f64 {
    const REFERENCE_PRESSURE_PA: f64 = 101_325.0;
    const REFERENCE_TEMPERATURE_K: f64 = 293.15;
    const TRIPLE_POINT_K: f64 = 273.16;

    let kelvin = temperature_c + 273.15;
    let t_rel = kelvin / REFERENCE_TEMPERATURE_K;
    let p_rel = pressure_pa / REFERENCE_PRESSURE_PA;

    // Molar concentration of water vapour, percent.
    let saturation = 10f64.powf(-6.8346 * (TRIPLE_POINT_K / kelvin).powf(1.261) + 4.6151);
    let h = relative_humidity_percent * saturation / p_rel;

    // Relaxation frequencies of oxygen and nitrogen, Hz.
    let f_oxygen = p_rel * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    let f_nitrogen = p_rel
        * t_rel.powf(-0.5)
        * (9.0 + 280.0 * h * (-4.170 * (t_rel.powf(-1.0 / 3.0) - 1.0)).exp());

    let f2 = frequency_hz * frequency_hz;
    let classical = 1.84e-11 * t_rel.sqrt() / p_rel;
    let oxygen = 0.01275 * (-2239.1 / kelvin).exp() / (f_oxygen + f2 / f_oxygen);
    let nitrogen = 0.1068 * (-3352.0 / kelvin).exp() / (f_nitrogen + f2 / f_nitrogen);
    8.686 * f2 * (classical + t_rel.powf(-2.5) * (oxygen + nitrogen))
}

/// Attenuation per octave band, dB per metre, taken at the band centre.
pub(crate) fn band_attenuation_db_per_m(air: &AirConfig) -> [f64; BAND_COUNT] {
    BAND_CENTERS_HZ.map(|frequency| {
        attenuation_db_per_m(
            frequency,
            air.temperature_c,
            air.relative_humidity,
            air.pressure_pa,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_per_km(frequency: f64, temperature_c: f64, humidity: f64) -> f64 {
        1000.0 * attenuation_db_per_m(frequency, temperature_c, humidity, 101_325.0)
    }

    #[test]
    fn matches_the_standard_at_20_degrees_and_50_percent() {
        // ISO 9613-1, table 1, 20 °C and 50 % relative humidity.
        let at_1k = db_per_km(1000.0, 20.0, 50.0);
        let at_8k = db_per_km(8000.0, 20.0, 50.0);
        println!(
            "air absorption at 20 °C, 50 %: {at_1k:.3} dB/km at 1 kHz, {at_8k:.2} dB/km at 8 kHz"
        );
        assert!((at_1k - 4.66).abs() < 0.03, "1 kHz: {at_1k}");
        assert!((at_8k - 105.0).abs() < 1.0, "8 kHz: {at_8k}");
    }

    #[test]
    fn matches_the_octave_band_table_of_iso_9613_2() {
        // ISO 9613-2, table 2: dB/km at the exact midband frequencies of the
        // octave bands 63 Hz to 8 kHz, which are 1000·10^(3n/10) Hz.
        let rows: [(f64, f64, [f64; 8]); 4] = [
            (10.0, 70.0, [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0]),
            (20.0, 70.0, [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6]),
            (15.0, 20.0, [0.3, 0.6, 1.2, 2.7, 8.2, 28.2, 88.8, 202.0]),
            (15.0, 80.0, [0.1, 0.3, 1.1, 2.4, 4.1, 8.3, 23.7, 82.8]),
        ];
        for (temperature, humidity, expected) in rows {
            for (i, want) in expected.iter().enumerate() {
                let frequency = 1000.0 * 10f64.powf(0.3 * (i as f64 - 4.0));
                let got = db_per_km(frequency, temperature, humidity);
                // The table is rounded to one decimal or three digits.
                let tolerance = 0.05 + 0.006 * want;
                assert!(
                    (got - want).abs() <= tolerance,
                    "{temperature} °C, {humidity} %, {frequency:.0} Hz: {got:.3} against {want}"
                );
            }
        }
    }

    #[test]
    fn grows_with_frequency_and_scales_with_pressure() {
        let bands = band_attenuation_db_per_m(&AirConfig::default());
        for pair in bands.windows(2) {
            assert!(pair[1] > pair[0]);
        }
        // Far above both relaxation frequencies only the classical term
        // is left, which is inversely proportional to pressure.
        let low = attenuation_db_per_m(1.0e6, 20.0, 50.0, 50_000.0);
        let high = attenuation_db_per_m(1.0e6, 20.0, 50.0, 100_000.0);
        assert!((low / high - 2.0).abs() < 0.05);
    }
}
