use bevy::prelude::*;
use microvox::MicrovoxPlugin;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, MicrovoxPlugin))
        .run();
}
